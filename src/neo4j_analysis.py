import pandas as pd
import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")
if not URI or not USERNAME or not PASSWORD:
    raise ValueError("Neo4j credentials missing. Check your .env file.")

# Connect to Neo4j
driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Clean missing values
for col in ["brand", "category", "product_name", "review_text", "sentiment"]:
    df[col] = df[col].fillna("Unknown").astype(str)

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")


# Create graph
def create_graph(tx, rows):

    query = """
    UNWIND $rows AS row

    MERGE (b:Brand {name: row.brand})
    MERGE (c:Category {name: row.category})
    MERGE (p:Product {name: row.product_name})

    MERGE (r:Review {
        review_text: row.review_text,
        product_name: row.product_name
    })

    SET r.sentiment = row.sentiment,
        r.rating = row.rating

    MERGE (b)-[:OWNS]->(p)
    MERGE (p)-[:BELONGS_TO]->(c)
    MERGE (p)-[:HAS_REVIEW]->(r)
    """

    tx.run(query, rows=rows)


try:

    driver.verify_connectivity()

    print("Neo4j Connected Successfully!")

    with driver.session(database="neo4j") as session:

        session.run("""
        CREATE CONSTRAINT product_name IF NOT EXISTS
        FOR (p:Product)
        REQUIRE p.name IS UNIQUE
        """)

        session.run("""
        CREATE CONSTRAINT brand_name IF NOT EXISTS
        FOR (b:Brand)
        REQUIRE b.name IS UNIQUE
        """)

        for start in range(0, len(df), 500):

            batch = df.iloc[start:start + 500]

            rows = batch[
                [
                    "brand",
                    "category",
                    "product_name",
                    "review_text",
                    "sentiment",
                    "rating"
                ]
            ].to_dict("records")

            session.execute_write(create_graph, rows)

            print("Processed:", min(start + 500, len(df)), "/", len(df))

    print("\nNeo4j Knowledge Graph Created Successfully!")
    print("Total reviews processed:", len(df))

except Exception as e:

    print("Neo4j Error:", e)

finally:

    driver.close()