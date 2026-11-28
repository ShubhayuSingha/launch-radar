"""Neo4j Graph DB client for multi-hop tag discovery and studio lineage queries."""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase

from src.config import settings


class Neo4jClient:
    """Thin wrapper around the Neo4j driver configured from settings."""

    def __init__(self) -> None:
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        self.database = settings.neo4j_database

    def close(self) -> None:
        self.driver.close()

    def init_constraints(self) -> None:
        """Create uniqueness constraints for Game, Tag, and Studio nodes."""
        queries = [
            "CREATE CONSTRAINT game_id IF NOT EXISTS FOR (g:Game) REQUIRE g.app_id IS UNIQUE",
            "CREATE CONSTRAINT tag_name IF NOT EXISTS FOR (t:Tag) REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT studio_name IF NOT EXISTS FOR (s:Studio) REQUIRE s.name IS UNIQUE",
        ]
        for q in queries:
            self.driver.execute_query(q, database_=self.database)

    def upsert_games_batch(self, games: list[dict[str, Any]], batch_size: int = 250) -> None:
        """Batch-merge Game, Tag, and Studio nodes and relationships."""
        cypher = """
        UNWIND $rows AS row
        MERGE (g:Game {app_id: row.app_id})
        SET g.name = row.name,
            g.price_usd = row.price_usd,
            g.bayesian_score = row.bayesian_score,
            g.total_reviews = row.total_reviews
        WITH g, row
        FOREACH (tag_name IN row.tag_list |
            MERGE (t:Tag {name: tag_name})
            MERGE (g)-[:HAS_TAG]->(t)
        )
        FOREACH (studio_name IN row.studio_list |
            MERGE (s:Studio {name: studio_name})
            MERGE (g)-[:DEVELOPED_BY]->(s)
        )
        """
        for i in range(0, len(games), batch_size):
            batch = games[i : i + batch_size]
            self.driver.execute_query(cypher, rows=batch, database_=self.database)

    def find_games_by_tags(self, tags: list[str], limit: int = 30) -> list[dict[str, Any]]:
        """Find games connected to ALL requested tags (case-insensitive substring match)."""
        lowered = [t.strip().lower() for t in tags if t.strip()]
        if not lowered:
            return []

        cypher = """
        UNWIND $tags AS req_tag
        MATCH (g:Game)-[:HAS_TAG]->(t:Tag)
        WHERE toLower(t.name) CONTAINS req_tag
        WITH g, COUNT(DISTINCT req_tag) AS matched_count
        WHERE matched_count = $expected_count
        RETURN g.app_id AS app_id,
               g.name AS name,
               g.price_usd AS price_usd,
               g.bayesian_score AS bayesian_score,
               g.total_reviews AS total_reviews
        ORDER BY g.bayesian_score DESC, g.total_reviews DESC
        LIMIT $limit
        """
        res = self.driver.execute_query(
            cypher,
            tags=lowered,
            expected_count=len(lowered),
            limit=limit,
            database_=self.database,
        )
        return [dict(record) for record in res.records]

    def find_tag_opportunities(
        self,
        base_tag: str,
        min_games: int = 5,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Find 2-hop co-occurring tags around base_tag ranked by average Bayesian score."""
        cypher = """
        MATCH (base:Tag)<-[:HAS_TAG]-(g:Game)-[:HAS_TAG]->(other:Tag)
        WHERE toLower(base.name) = toLower($base_tag)
          AND toLower(other.name) <> toLower($base_tag)
        WITH other.name AS paired_tag,
             COUNT(DISTINCT g) AS game_count,
             ROUND(AVG(g.bayesian_score) * 100, 1) AS avg_bayesian_pct
        WHERE game_count >= $min_games
        RETURN paired_tag, game_count, avg_bayesian_pct
        ORDER BY avg_bayesian_pct DESC, game_count ASC
        LIMIT $limit
        """
        res = self.driver.execute_query(
            cypher,
            base_tag=base_tag.strip(),
            min_games=min_games,
            limit=limit,
            database_=self.database,
        )
        return [dict(record) for record in res.records]

    def get_studio_catalog(self, studio_name: str, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve all games developed by a studio."""
        cypher = """
        MATCH (g:Game)-[:DEVELOPED_BY]->(s:Studio)
        WHERE toLower(s.name) CONTAINS toLower($studio_name)
        RETURN g.app_id AS app_id,
               g.name AS name,
               s.name AS studio,
               g.price_usd AS price_usd,
               g.bayesian_score AS bayesian_score,
               g.total_reviews AS total_reviews
        ORDER BY g.total_reviews DESC
        LIMIT $limit
        """
        res = self.driver.execute_query(
            cypher,
            studio_name=studio_name.strip(),
            limit=limit,
            database_=self.database,
        )
        return [dict(record) for record in res.records]
