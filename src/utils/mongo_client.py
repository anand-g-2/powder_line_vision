"""
src/utils/mongo_client.py

Thin wrapper around pymongo for common CRUD operations. Generic across
collections — this module doesn't know anything about weighing events;
src/pipeline/weighing_station.py is what points it at a specific
database/collection and decides what documents to write.
"""
from __future__ import annotations

from typing import Any

import structlog
from pymongo import MongoClient
from pymongo.collection import Collection

log = structlog.get_logger(__name__)


class MongoRepository:
    def __init__(
        self,
        uri: str,
        database: str,
        collection: str,
        server_selection_timeout_ms: int = 5000,
    ) -> None:
        """
        Args:
            uri: MongoDB connection URI, e.g. mongodb://localhost:27017.
            database: Database name.
            collection: Collection name within that database.
            server_selection_timeout_ms: How long to wait for a server
                before failing an operation, rather than pymongo's
                default ~30s -- an unreachable local MongoDB shouldn't
                be able to stall the caller for that long.
        """
        self.uri = uri
        self.database = database
        self.collection = collection
        self._client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=server_selection_timeout_ms)
        self._collection: Collection = self._client[database][collection]

    def insert_one(self, document: dict[str, Any]) -> str:
        """Inserts one document, returns its inserted _id as a string."""
        result = self._collection.insert_one(document)
        return str(result.inserted_id)

    def insert_many(self, documents: list[dict[str, Any]]) -> list[str]:
        """Inserts multiple documents, returns their inserted _ids as strings."""
        result = self._collection.insert_many(documents)
        return [str(object_id) for object_id in result.inserted_ids]

    def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        return self._collection.find_one(query)

    def find(self, query: dict[str, Any] | None = None, limit: int = 0) -> list[dict[str, Any]]:
        """Args:
            query: Filter; None (default) matches every document.
            limit: Maximum documents to return; 0 (default) means
                unlimited.
        """
        cursor = self._collection.find(query or {})
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def update_one(self, query: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> int:
        """Sets the fields in `update` on the first document matching
        `query` (a plain field: value mapping, not a raw Mongo update
        operator document). Returns the number of matched documents."""
        result = self._collection.update_one(query, {"$set": update}, upsert=upsert)
        return result.matched_count

    def delete_one(self, query: dict[str, Any]) -> int:
        """Returns the number of deleted documents (0 or 1)."""
        result = self._collection.delete_one(query)
        return result.deleted_count

    def delete_many(self, query: dict[str, Any]) -> int:
        """Returns the number of deleted documents."""
        result = self._collection.delete_many(query)
        return result.deleted_count

    def close(self) -> None:
        self._client.close()
