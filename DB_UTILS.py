import sqlite3
import aiosqlite
import os
import dotenv
import asyncio

dotenv.load_dotenv()
DB_PATH = os.getenv("DB_PATH")

# ── Lock Management ───────────────────────────────────────────────────────────
_db_locks = {}

def _get_lock():
    loop = asyncio.get_running_loop()
    if loop not in _db_locks:
        _db_locks[loop] = asyncio.Lock()
    return _db_locks[loop]

# ── Synchronous (used at startup only) ───────────────────────────────────────
def createDatabase():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS papers (
            entry_id TEXT PRIMARY KEY,
            score REAL,
            published_year TEXT,
            abstract TEXT,
            title TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id TEXT,
            summary TEXT,
            FOREIGN KEY(entry_id) REFERENCES papers(entry_id)
        )
    """)

    connection.commit()
    connection.close()


# ── Async DB Operations ─────────────────────────────────────────────────────
async def checkPaperExists(entry_id: str) -> bool:
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT 1 FROM papers WHERE entry_id = ?", (entry_id,))
        exists = await cursor.fetchone()
        return exists is not None


async def AddPaperSummary(entry_id: str, summary: str):
    async with _get_lock():
        async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
            await db.execute("INSERT INTO summaries (entry_id, summary) VALUES (?, ?)", (entry_id, summary))
            await db.commit()


async def RetrievePaperSummary(entry_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT summary FROM summaries WHERE entry_id = ?", (entry_id,))
        result = await cursor.fetchone()
        return result[0] if result else None

def RetrievePaperReferences(entry_id: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT references_list FROM summaries WHERE entry_id = ?", (entry_id,))
    result = cursor.fetchone()

    connection.close()
    return result[0] if result else None

async def AddPaper(entry_id: str, score: float, publised_year: str, abstract: str, title: str):
    async with _get_lock():
        async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
            await db.execute("INSERT INTO papers (entry_id, score, published_year, abstract, title) VALUES (?,?,?,?,?)", (entry_id, score, publised_year, abstract, title))
            await db.commit()

async def GetPaperScore(entry_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT score FROM papers WHERE entry_id = ?", (entry_id,))
        result = await cursor.fetchone()
        return result[0]

async def GetTop12Papers():
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT * FROM papers ORDER BY score DESC LIMIT 12")
        result = await cursor.fetchall()
        return result