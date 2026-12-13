"""Append-only events and task revisions. Each support group is sufficient alone."""
import sqlite3
import json
from datetime import datetime, timezone


class Log:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY, ts_arrival TEXT NOT NULL, kind TEXT NOT NULL,
          cam_id TEXT, payload JSON NOT NULL, supersedes INTEGER UNIQUE REFERENCES events(id));
        CREATE TABLE IF NOT EXISTS tasks(
          id INTEGER, version INTEGER, kind TEXT NOT NULL, target JSON NOT NULL,
          state TEXT CHECK(state IN ('PROPOSED','APPROVED','WITHDRAWAL_PENDING','ACK','DONE')),
          PRIMARY KEY(id,version));
        CREATE TABLE IF NOT EXISTS task_support(
          task_id INTEGER, event_id INTEGER REFERENCES events(id), group_id INTEGER,
          PRIMARY KEY(task_id,event_id,group_id));
        """)
        for table in ('events','tasks','task_support'):
            for op in ('UPDATE','DELETE'):
                self.db.execute(f"""CREATE TRIGGER IF NOT EXISTS block_{table}_{op}
                    BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append only'); END""")

    def active(self):
        return [dict(r) | {'payload': json.loads(r['payload'])} for r in self.db.execute(
            'SELECT * FROM events WHERE id NOT IN (SELECT supersedes FROM events WHERE supersedes IS NOT NULL) ORDER BY id')]

    def record(self, kind, cam_id=None, payload=None, supersedes=None):
        with self.db:
            key = self.db.execute('INSERT INTO events VALUES(NULL,?,?,?,?,?)',
                (datetime.now(timezone.utc).isoformat(), kind, cam_id,
                 json.dumps(payload or {}), supersedes)).lastrowid
            if supersedes is not None:
                for task in self.latest():
                    if task['state'] in ('PROPOSED','APPROVED') and not self.db.execute("""
                      SELECT group_id FROM task_support s LEFT JOIN events e ON e.supersedes=s.event_id
                      WHERE task_id=? GROUP BY group_id HAVING count(e.id)=0""",(task['id'],)).fetchone():
                        self._append(task,'WITHDRAWAL_PENDING')
            return key

    def latest(self):
        return [dict(r) | {'target':json.loads(r['target'])} for r in self.db.execute(
            'SELECT * FROM tasks t WHERE version=(SELECT max(version) FROM tasks WHERE id=t.id) ORDER BY id')]

    def propose(self, kind, target, groups):
        active = {r['id'] for r in self.active()}
        if not groups or any(not g or not set(g)<=active for g in groups):
            raise ValueError("Each support group needs active evidence")
        with self.db:
            key = self.db.execute('SELECT coalesce(max(id),0)+1 FROM tasks').fetchone()[0]
            self.db.execute("INSERT INTO tasks VALUES(?,1,?,?,'PROPOSED')",(key,kind,json.dumps(target)))
            self.db.executemany('INSERT INTO task_support VALUES(?,?,?)',
                [(key,e,i) for i,g in enumerate(groups) for e in set(g)])
            return key

    def _append(self,t,state):
        self.db.execute('INSERT INTO tasks VALUES(?,?,?,?,?)',
            (t['id'],t['version']+1,t['kind'],json.dumps(t['target']),state))

    def transition(self,key,state):
        with self.db:
            t=next(t for t in self.latest() if t['id']==key)
            if {'PROPOSED':'APPROVED','APPROVED':'DONE','WITHDRAWAL_PENDING':'ACK'}.get(t['state'])!=state:
                raise ValueError('Invalid task transition')
            self._append(t,state)

    def replay(self,initial,update,plan):
        state=initial()
        for event in self.active():
            state=update(state,event)
        return plan(state)
