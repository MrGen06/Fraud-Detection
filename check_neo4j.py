import os, sys
from dotenv import load_dotenv
load_dotenv()
uri = os.getenv('NEO4J_URI', '')
user = os.getenv('NEO4J_USER', '')
print(f'URI prefix: {uri[:30]}...')
print(f'User: {user}')
try:
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, os.getenv('NEO4J_PASSWORD', '')))
    with driver.session() as s:
        cnt = s.run('MATCH (n:Transaction) RETURN count(n) AS cnt').single()['cnt']
        print(f'Transaction nodes: {cnt}')
        cnt2 = s.run('MATCH (n:Device) RETURN count(n) AS cnt').single()['cnt']
        print(f'Device nodes: {cnt2}')
    driver.close()
    print('NEO4J CONNECTION: OK')
    sys.exit(0)
except Exception as e:
    print(f'NEO4J CONNECTION FAILED: {e}')
    sys.exit(1)
