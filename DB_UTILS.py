import sqlite3
import os
import dotenv

dotenv.load_dotenv()
DB_PATH = os.getenv("DB_PATH")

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


def checkPaperExists(entry_id: str) -> bool:
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT 1 FROM papers WHERE entry_id = ?", (entry_id,))
    exists = cursor.fetchone()

    connection.close()
    return exists is not None


def AddPaperSummary(entry_id: str, summary: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("INSERT INTO summaries (entry_id, summary) VALUES (?, ?)", (entry_id, summary))

    connection.commit()
    connection.close()


def RetrievePaperSummary(entry_id: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT summary FROM summaries WHERE entry_id = ?", (entry_id,))
    result = cursor.fetchone()

    connection.close()
    return result[0] if result else None

def RetrievePaperReferences(entry_id: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT references_list FROM summaries WHERE entry_id = ?", (entry_id,))
    result = cursor.fetchone()

    connection.close()
    return result[0] if result else None

def AddPaper(entry_id: str, score: float, publised_year: str, abstract: str, title: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("INSERT INTO papers (entry_id, score, published_year, abstract, title) VALUES (?,?,?,?,?)", (entry_id, score, publised_year, abstract, title))

    connection.commit()
    connection.close()

def GetPaperScore(entry_id: str):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT score FROM papers WHERE entry_id = ?", (entry_id,))
    result = cursor.fetchone()

    connection.close()
    return result[0]

def GetTop12Papers():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT * FROM papers ORDER BY score DESC LIMIT 12")
    result = cursor.fetchall()
    connection.close()
    return result