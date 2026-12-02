"""Read-only retrieval replay for paired formal benchmark runs."""

from contextlib import closing
import hashlib
import json
import sqlite3

from .week1_tasks import history_digest, json_text, task_key


def digest(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def question_text(example):
    question = example["question"]
    if example.get("question_date"):
        return f"[Question date: {example['question_date']}]\n{question}"
    return question


def evidence_text(data):
    return "\n\n".join(f"[Memory {row['id']}]\n{row['content']}" for row in data)


def question_hash(example):
    return digest({"id": example["id"], "question": question_text(example), "history": history_digest(example)})


def read_retrieval(source, benchmark, methods, examples, selection, data_manifest, answer_system, tokenizer):
    manifest = json.loads((source / "manifest.json").read_text())
    selected = (source / "selection.json").read_bytes()
    if (manifest["run_id"] != source.name or manifest.get("benchmark") != benchmark
            or not set(methods) <= set(manifest["methods"])
            or manifest.get("answer_system") != answer_system
            or manifest.get("evidence_budget_tokens") != 16000
            or hashlib.sha256(selected).hexdigest() != manifest["selection_sha256"]
            or json.loads(selected)["examples"][:len(selection)] != selection
            or json.loads((source / "data-manifest.json").read_text()) != data_manifest):
        raise ValueError("source run selection, frozen dataset, or answer prompt does not match")
    db = source / "tasks.sqlite3"
    wal = db.with_name(db.name + "-wal")
    if not db.is_file() or (wal.exists() and wal.stat().st_size):
        raise ValueError("source must have a closed, checkpointed task database")
    before = db.stat()
    with db.open("rb") as stream:
        source_db_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    protocol = manifest["protocol_sha256"]
    records = {}
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        for method in methods:
            for item in examples:
                task_id = task_key("qa", method, item["id"])
                build_id = task_key("build", method, item["group"])
                task = con.execute("""SELECT history_sha256,protocol_sha256,dataset,group_id,question_id
                    FROM tasks WHERE task_id=? AND kind='qa' AND method=?""", (task_id, method)).fetchone()
                build = con.execute("""SELECT receipt FROM tasks WHERE task_id=? AND state='success'
                    AND protocol_sha256=?""", (build_id, protocol)).fetchone()
                stored = con.execute("SELECT payload FROM stages WHERE task_id=? AND name='retrieval'", (task_id,)).fetchone()
                history = history_digest(item)
                if task != (history, protocol, item["dataset"], item["group"], item["id"]) or not build or not stored:
                    raise ValueError(f"missing frozen retrieval for {method} {item['id']}")
                receipt = json.loads(build[0])
                row = json.loads(stored[0])
                if (receipt.get("history_complete") is not True or receipt.get("history_sha256") != history
                        or row.get("run_id") != source.name or row.get("method") != method
                        or any(row.get(key) != item[key] for key in ("dataset", "group", "id", "category"))
                        or not isinstance(row.get("data"), list)
                        or row["evidence_tokens"] != len(tokenizer.encode(evidence_text(row["data"])))
                        or row["evidence_tokens"] > 16000):
                    raise ValueError(f"invalid frozen retrieval for {method} {item['id']}")
                records[task_id] = {"question_sha256": question_hash(item),
                                    "evidence_sha256": digest(row["data"]),
                                    **{key: row[key] for key in ("data", "evidence_tokens", "search_seconds")}}
    after = db.stat()
    if ((before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns)
            or (wal.exists() and wal.stat().st_size)):
        raise ValueError("source task database changed during retrieval snapshot")
    build_routes = manifest.get("build_routes", (manifest.get("answer_replay") or {}).get("source_build_routes"))
    build_identity = {"source_build_routes": build_routes} if build_routes is not None else {}
    return {"source_run_id": source.name, "source_protocol_sha256": protocol, **build_identity,
            "source_selection_sha256": manifest["selection_sha256"],
            "source_db_sha256": source_db_sha256, "records": records}


def install_retrieval(store, manifest, examples, methods, replay):
    """Install evidence and history attestations atomically. No index is created."""
    with store.connection as con:
        for method in methods:
            for item in examples:
                task = store.question(method, item["id"])
                build = store.build(method, item["group"])
                record = replay["records"][task["task_id"]]
                if (record["question_sha256"] != question_hash(item)
                        or record["evidence_sha256"] != digest(record["data"])):
                    raise ValueError("frozen question or evidence changed")
                identity = {"run_id": manifest["run_id"], "method": method,
                            **{key: item[key] for key in ("dataset", "group", "id", "category")}}
                source = replay["source_run_id"]
                receipt = {**identity, "success": True, "history_complete": True,
                           "history_sha256": history_digest(item), "seconds": 0,
                           "source_messages": sum(len(s["messages"]) for s in item["sessions"]),
                           "source_tokens": item["source_tokens"], "parent_run_id": source,
                           "protocol_sha256": manifest["protocol_sha256"]}
                row = {**identity, **record, "parent_run_id": source}
                existing = store.stage(task["task_id"], "retrieval")
                if existing is not None and existing != row:
                    raise ValueError("persisted retrieval differs from the frozen evidence")
                if existing is None:
                    if any(store.stage(task["task_id"], stage) is not None for stage in ("answer", "judge", "score")):
                        raise ValueError("persisted answer stages lack frozen retrieval")
                    con.execute("INSERT INTO stages VALUES (?, 'retrieval', ?)", (task["task_id"], json_text(row)))
                if build["state"] != "success":
                    con.execute("""UPDATE tasks SET state='success',completed_units=total_units,receipt=?,error=NULL
                        WHERE task_id=? AND index_path IS NULL""", (json_text(receipt), build["task_id"]))
                store.require_history(task["task_id"])
