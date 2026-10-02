"""
Topic 14: Zero-Downtime Blue/Green Vector Collection Alias Swap Protocol.

JS/TS Analogy:
    Blue/Green alias swapping is like atomic symlink switching or Kubernetes Service routing:
    ```typescript
    await qdrant.updateAliases({
        actions: [
            { deleteAlias: { aliasName: 'kb_live', collectionName: 'kb_v1_blue' } },
            { createAlias: { aliasName: 'kb_live', collectionName: 'kb_v2_green' } }
        ]
    });
    ```
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel
from qdrant_client.http import models as qmodels

from src.config import settings
from src.core.vector_store import vector_store

# [WHY WE CHOSE THIS]:
# Re-embedding 50M vectors takes 6-24 hours. Mutating live collections in-place degrades query latency
# and leaves users with half-indexed search results.
# The Blue/Green alias swap builds the new index completely offline in a Green collection,
# runs canary verification tests, and atomically flips the production alias in a single transaction.


class BlueGreenSwapReport(BaseModel):
    """Audit report recording the outcome of an atomic blue/green vector collection alias swap."""
    old_active_collection: str
    new_active_collection: str
    alias_name: str
    canary_tests_passed: bool
    swap_successful: bool
    details: str


class BlueGreenIndexManager:
    """Manages zero-downtime collection migrations, canary testing, and alias promotion."""

    @classmethod
    async def run_canary_validation(cls, target_collection: str, tenant_id: str) -> bool:
        """
        Executes canary queries against the newly indexed Green collection before promoting to live traffic.

        Args:
            target_collection (str): Parameter for target collection.
            tenant_id (str): Unique multi-tenant isolation identifier.

        Returns:
            bool: True if the run canary validation operation succeeded/evaluated positive, False otherwise.
        """
        if not vector_store.client:
            return True

        canary_queries = ["enterprise security policy", "database disaster recovery", "api rate limits"]
        from src.core.embeddings import embedding_service
        for q in canary_queries:
            vec = embedding_service.get_embedding(q)
            results = await vector_store.dense_search(
                query_vector=vec,
                tenant_id=tenant_id,
                limit=3,
                collection_name=target_collection
            )
            # Ensure index returns valid structures
            if not isinstance(results, list):
                return False
        return True

    @classmethod
    async def execute_blue_green_swap(
        cls,
        alias_name: str = settings.QDRANT_COLLECTION_NAME,
        blue_name: str = "kb_v1_blue",
        green_name: str = "kb_v2_green",
        tenant_id: str = "default_tenant"
    ) -> BlueGreenSwapReport:
        """
        Performs the complete Blue/Green lifecycle:

        1. Canary health check on Green collection.
        2. Atomic alias swap: delete alias from Blue -> create alias to Green.

        Args:
            alias_name (str): Name of the vector collection or alias index. (default: settings.QDRANT_COLLECTION_NAME)
            blue_name (str): Parameter for blue name. (default: 'kb_v1_blue')
            green_name (str): Parameter for green name. (default: 'kb_v2_green')
            tenant_id (str): Unique multi-tenant isolation identifier. (default: 'default_tenant')

        Returns:
            BlueGreenSwapReport: Instance of `BlueGreenSwapReport`.
        """
        if not vector_store.client:
            await vector_store.connect()

        # Ensure collections exist
        await vector_store.init_collection(blue_name)
        await vector_store.init_collection(green_name)

        # 1. Canary Validation
        passed = await cls.run_canary_validation(target_collection=green_name, tenant_id=tenant_id)
        if not passed:
            return BlueGreenSwapReport(
                old_active_collection=blue_name,
                new_active_collection=green_name,
                alias_name=alias_name,
                canary_tests_passed=False,
                swap_successful=False,
                details="ABORTED: Green collection failed pre-promotion canary validation."
            )

        # 2. Atomic Alias Update Action in Qdrant
        try:
            # Check existing aliases
            ops = [
                qmodels.CreateAliasOperation(
                    create_alias=qmodels.CreateAlias(collection_name=green_name, alias_name=alias_name)
                )
            ]
            try:
                aliases_res = await vector_store.client.get_collection_aliases(collection_name=blue_name)
                if any(a.alias_name == alias_name for a in aliases_res.aliases):
                    ops.insert(0, qmodels.DeleteAliasOperation(
                        delete_alias=qmodels.DeleteAlias(alias_name=alias_name)
                    ))
            except Exception:
                pass

            await vector_store.client.update_collection_aliases(
                change_aliases_operations=ops
            )
            return BlueGreenSwapReport(
                old_active_collection=blue_name,
                new_active_collection=green_name,
                alias_name=alias_name,
                canary_tests_passed=True,
                swap_successful=True,
                details=f"SUCCESS: Alias '{alias_name}' atomically pointed from '{blue_name}' to '{green_name}'."
            )
        except Exception as e:
            return BlueGreenSwapReport(
                old_active_collection=blue_name,
                new_active_collection=green_name,
                alias_name=alias_name,
                canary_tests_passed=True,
                swap_successful=False,
                details=f"Swap execution error: {str(e)}"
            )


blue_green_manager = BlueGreenIndexManager()
