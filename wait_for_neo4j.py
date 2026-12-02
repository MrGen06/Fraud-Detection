"""
Retry Neo4j connectivity check every 30 seconds for up to 5 minutes.
Run this while resuming AuraDB from the console.
"""
import os, sys, time
from dotenv import load_dotenv
load_dotenv()

uri      = os.getenv('NEO4J_URI', '')
user     = os.getenv('NEO4J_USER', '')
password = os.getenv('NEO4J_PASSWORD', '')

from neo4j import GraphDatabase

deadline = time.time() + 300  # 5 minutes
attempt  = 0
while time.time() < deadline:
    attempt += 1
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as s:
            cnt = s.run('MATCH (n:Transaction) RETURN count(n) AS cnt').single()['cnt']
        driver.close()
        print(f'[{attempt}] NEO4J OK — Transaction nodes: {cnt}')
        sys.exit(0)
    except Exception as e:
        remaining = int(deadline - time.time())
        print(f'[{attempt}] Not ready ({e.__class__.__name__}). Retrying in 30s... ({remaining}s left)')
        time.sleep(30)

print('Timed out — AuraDB still unreachable after 5 minutes.')
sys.exit(1)
