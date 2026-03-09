"""
Qdrant Vector Database Client for Vetted.ai
Handles all vector embedding storage and semantic search operations
"""

import os
import logging
from typing import Any, Dict, List, Optional
from uuid import uuid4

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

load_dotenv()

logger = logging.getLogger(__name__)

# Collection names
COLLECTION_BIOGRAPHY = "candidate_biographies"
COLLECTION_BLUEPRINTS = "project_blueprints"
COLLECTION_EVIDENCE = "project_evidence"
COLLECTION_REPORTS = "project_reports"
COLLECTION_SKILLS = "candidate_skills"
COLLECTION_REPO_DOCUMENTS = "repository_documents"  # For ingested repo files
# Combined: biographies, blueprints, evidence, reports, skills
COLLECTION_UNIFIED = "candidate_unified_profiles"

# Google embeddings dimension
EMBEDDING_DIMENSION = 768


class QdrantVectorDB:
    """
    Qdrant client for Vetted.ai vector embedding operations
    Supports both cloud and local deployments
    """

    def __init__(self):
        """Initialize Qdrant client"""
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")  # Optional for cloud

        # Initialize client
        if self.qdrant_api_key:
            # Qdrant Cloud
            self.client = QdrantClient(
                url=self.qdrant_url,
                api_key=self.qdrant_api_key
            )
            logger.info(f"Connected to Qdrant Cloud: {self.qdrant_url}")
        else:
            # Local Qdrant
            self.client = QdrantClient(url=self.qdrant_url)
            logger.info(f"Connected to local Qdrant: {self.qdrant_url}")

        # Initialize collections
        self._ensure_collections()

    def _ensure_collections(self):
        """Create collections if they don't exist and ensure payload indexes"""
        collections = [
            COLLECTION_BIOGRAPHY,
            COLLECTION_BLUEPRINTS,
            COLLECTION_EVIDENCE,
            COLLECTION_REPORTS,
            COLLECTION_SKILLS,
            COLLECTION_REPO_DOCUMENTS,
            COLLECTION_UNIFIED
        ]

        existing = [c.name for c in self.client.get_collections().collections]
        logger.info(f"Existing Qdrant collections: {existing}")

        for collection_name in collections:
            if collection_name not in existing:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=EMBEDDING_DIMENSION,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {collection_name}")

        # Create payload indexes for filterable fields
        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self):
        """Create payload indexes for fields used in filters"""
        # Define indexes needed per collection
        index_configs = {
            COLLECTION_BIOGRAPHY: ["candidate_id"],
            COLLECTION_BLUEPRINTS: ["candidate_id", "project_id", "tech_stack"],
            COLLECTION_EVIDENCE: ["candidate_id", "project_id"],
            COLLECTION_REPORTS: ["candidate_id", "project_id", "vetted_score", "readiness_level"],
            COLLECTION_SKILLS: ["candidate_id", "tech_stack", "domains", "vetted_score"],
            COLLECTION_REPO_DOCUMENTS: [
                "candidate_id", "project_id", "file_type", "is_code"],
            COLLECTION_UNIFIED: [
                "candidate_id", "project_id", "content_type", "tech_stack",
                "domains", "vetted_score", "readiness_level"]
        }

        for collection_name, fields in index_configs.items():
            for field in fields:
                try:
                    # Determine field type for index
                    if field in ["vetted_score"]:
                        field_schema = models.PayloadSchemaType.INTEGER
                    elif field in ["is_code"]:
                        field_schema = models.PayloadSchemaType.BOOL
                    elif field in ["tech_stack", "domains"]:
                        # Array fields use keyword type
                        field_schema = models.PayloadSchemaType.KEYWORD
                    else:
                        field_schema = models.PayloadSchemaType.KEYWORD

                    self.client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field,
                        field_schema=field_schema
                    )
                    logger.debug(
                        f"Created index for {collection_name}.{field}")
                except Exception as e:
                    # Index might already exist, which is fine
                    if "already exists" not in str(e).lower():
                        logger.debug(
                            f"Index creation note for {collection_name}.{field}: {e}")

    # =========================================================================
    # BIOGRAPHY EMBEDDINGS (Candidate-level)
    # =========================================================================

    def store_biography(
        self,
        candidate_id: str,
        biography_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store candidate biography embedding

        Args:
            candidate_id: Unique candidate identifier
            biography_text: Full biography text
            embedding: Vector embedding (768 dim)
            metadata: Additional searchable metadata

        Returns:
            Point ID
        """
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "text": biography_text,
            "content_type": "biography",
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_BIOGRAPHY,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        logger.info(
            f"Stored biography embedding for candidate: {candidate_id}")
        return point_id

    def search_similar_biographies(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar candidates by biography

        Args:
            query_embedding: Query vector
            limit: Max results
            score_threshold: Minimum similarity score
            filters: Optional metadata filters

        Returns:
            List of matching candidates with scores
        """
        query_filter = self._build_filter(filters) if filters else None

        results = self.client.query_points(
            collection_name=COLLECTION_BIOGRAPHY,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "text": hit.payload.get("text"),
                "score": hit.score,
                "metadata": {k: v for k, v in hit.payload.items() if k not in ["candidate_id", "text"]}
            }
            for hit in results.points
        ]

    # =========================================================================
    # BLUEPRINT EMBEDDINGS (Project-level)
    # =========================================================================

    def store_blueprint(
        self,
        candidate_id: str,
        project_id: str,
        blueprint_text: str,
        embedding: List[float],
        tech_stack: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store project blueprint embedding"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": blueprint_text,
            "content_type": "blueprint",
            "tech_stack": tech_stack or [],
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_BLUEPRINTS,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        logger.info(f"Stored blueprint embedding for project: {project_id}")
        return point_id

    def search_similar_blueprints(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7,
        tech_stack_filter: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar projects by technical blueprint"""
        query_filter = None

        if tech_stack_filter:
            # Filter by any matching tech in stack
            query_filter = models.Filter(
                should=[
                    models.FieldCondition(
                        key="tech_stack",
                        match=models.MatchAny(any=tech_stack_filter)
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=COLLECTION_BLUEPRINTS,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "project_id": hit.payload.get("project_id"),
                "text": hit.payload.get("text"),
                "tech_stack": hit.payload.get("tech_stack"),
                "score": hit.score
            }
            for hit in results.points
        ]

    # =========================================================================
    # EVIDENCE EMBEDDINGS (Project-level)
    # =========================================================================

    def store_evidence(
        self,
        candidate_id: str,
        project_id: str,
        evidence_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store project evidence embedding"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": evidence_text,
            "content_type": "evidence",
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_EVIDENCE,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        logger.info(f"Stored evidence embedding for project: {project_id}")
        return point_id

    def search_similar_evidence(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar evidence patterns"""
        results = self.client.query_points(
            collection_name=COLLECTION_EVIDENCE,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "project_id": hit.payload.get("project_id"),
                "text": hit.payload.get("text"),
                "score": hit.score
            }
            for hit in results.points
        ]

    # =========================================================================
    # REPORT EMBEDDINGS (Project-level)
    # =========================================================================

    def store_report(
        self,
        candidate_id: str,
        project_id: str,
        report_text: str,
        embedding: List[float],
        vetted_score: Optional[int] = None,
        readiness_level: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store project report embedding with searchable metadata"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": report_text,
            "content_type": "report",
            "vetted_score": vetted_score,
            "readiness_level": readiness_level,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_REPORTS,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        logger.info(f"Stored report embedding for project: {project_id}")
        return point_id

    def search_similar_reports(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7,
        min_vetted_score: Optional[int] = None,
        readiness_level: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar reports with optional filters"""
        must_conditions = []

        if min_vetted_score is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="vetted_score",
                    range=models.Range(gte=min_vetted_score)
                )
            )

        if readiness_level:
            must_conditions.append(
                models.FieldCondition(
                    key="readiness_level",
                    match=models.MatchValue(value=readiness_level)
                )
            )

        query_filter = models.Filter(
            must=must_conditions) if must_conditions else None

        results = self.client.query_points(
            collection_name=COLLECTION_REPORTS,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "project_id": hit.payload.get("project_id"),
                "text": hit.payload.get("text"),
                "vetted_score": hit.payload.get("vetted_score"),
                "readiness_level": hit.payload.get("readiness_level"),
                "score": hit.score
            }
            for hit in results.points
        ]

    # =========================================================================
    # SKILLS EMBEDDINGS (Combined skills text)
    # =========================================================================

    def store_skills(
        self,
        candidate_id: str,
        skills_text: str,
        embedding: List[float],
        tech_stack: Optional[List[str]] = None,
        domains: Optional[List[str]] = None,
        freelance_opportunities: Optional[List[str]] = None,
        vetted_score: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store combined skills embedding for matching

        Args:
            candidate_id: Candidate identifier
            skills_text: Combined text of strengths, skills, opportunities
            embedding: Vector embedding
            tech_stack: List of technologies
            domains: Industry domains
            freelance_opportunities: Types of work they can do
            vetted_score: Overall score
            metadata: Additional data
        """
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "text": skills_text,
            "content_type": "skills",
            "tech_stack": tech_stack or [],
            "domains": domains or [],
            "freelance_opportunities": freelance_opportunities or [],
            "vetted_score": vetted_score,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_SKILLS,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        logger.info(f"Stored skills embedding for candidate: {candidate_id}")
        return point_id

    def search_candidates_by_skills(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7,
        tech_stack_filter: Optional[List[str]] = None,
        domains_filter: Optional[List[str]] = None,
        min_vetted_score: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search candidates by skills/opportunities match

        This is the primary matching function for client requirements
        """
        must_conditions = []

        if tech_stack_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="tech_stack",
                    match=models.MatchAny(any=tech_stack_filter)
                )
            )

        if domains_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="domains",
                    match=models.MatchAny(any=domains_filter)
                )
            )

        if min_vetted_score is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="vetted_score",
                    range=models.Range(gte=min_vetted_score)
                )
            )

        query_filter = models.Filter(
            must=must_conditions) if must_conditions else None

        results = self.client.query_points(
            collection_name=COLLECTION_SKILLS,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "text": hit.payload.get("text"),
                "tech_stack": hit.payload.get("tech_stack"),
                "domains": hit.payload.get("domains"),
                "freelance_opportunities": hit.payload.get("freelance_opportunities"),
                "vetted_score": hit.payload.get("vetted_score"),
                "score": hit.score
            }
            for hit in results.points
        ]

    # =========================================================================
    # REPOSITORY DOCUMENTS EMBEDDINGS (Ingested repo files)
    # =========================================================================

    def store_repo_document(
        self,
        candidate_id: str,
        project_id: str,
        file_path: str,
        content: str,
        embedding: List[float],
        file_type: str = None,
        is_code: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store a single repository document embedding

        Args:
            candidate_id: Candidate identifier
            project_id: Project/repo identifier
            file_path: Path to file within repo
            content: File content (may be truncated)
            embedding: Vector embedding
            file_type: File extension (py, js, etc.)
            is_code: Whether this is a code file
            metadata: Additional metadata

        Returns:
            Point ID
        """
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "file_path": file_path,
            "text": content[:5000],  # Limit stored text
            "file_type": file_type,
            "is_code": is_code,
            "content_type": "repo_document",
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_REPO_DOCUMENTS,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )

        return point_id

    def store_repo_documents_batch(
        self,
        candidate_id: str,
        project_id: str,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> int:
        """
        Store multiple repository document embeddings in batch

        Args:
            candidate_id: Candidate identifier
            project_id: Project/repo identifier  
            documents: List of document dicts with keys: file_path, text, file_type, is_code
            embeddings: List of corresponding embeddings

        Returns:
            Number of documents stored
        """
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings must have same length")

        points = []
        for doc, embedding in zip(documents, embeddings):
            point_id = str(uuid4())
            payload = {
                "candidate_id": candidate_id,
                "project_id": project_id,
                "file_path": doc.get("file_path", ""),
                "text": doc.get("text", "")[:5000],
                "file_type": doc.get("file_type", ""),
                "is_code": doc.get("is_code", True),
                "content_type": "repo_document"
            }
            points.append(PointStruct(
                id=point_id, vector=embedding, payload=payload))

        # Batch upsert
        self.client.upsert(
            collection_name=COLLECTION_REPO_DOCUMENTS,
            points=points
        )

        logger.info(
            f"Stored {len(points)} repo documents for project: {project_id}")
        return len(points)

    def search_repo_documents(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.7,
        candidate_id: Optional[str] = None,
        project_id: Optional[str] = None,
        file_type: Optional[str] = None,
        is_code: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """
        Search repository documents by semantic similarity

        Args:
            query_embedding: Query vector
            limit: Max results
            score_threshold: Minimum similarity
            candidate_id: Filter by candidate
            project_id: Filter by project
            file_type: Filter by file type (py, js, etc.)
            is_code: Filter by code files only

        Returns:
            List of matching documents with scores
        """
        must_conditions = []

        if candidate_id:
            must_conditions.append(
                models.FieldCondition(
                    key="candidate_id",
                    match=models.MatchValue(value=candidate_id)
                )
            )

        if project_id:
            must_conditions.append(
                models.FieldCondition(
                    key="project_id",
                    match=models.MatchValue(value=project_id)
                )
            )

        if file_type:
            must_conditions.append(
                models.FieldCondition(
                    key="file_type",
                    match=models.MatchValue(value=file_type)
                )
            )

        if is_code is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="is_code",
                    match=models.MatchValue(value=is_code)
                )
            )

        query_filter = models.Filter(
            must=must_conditions) if must_conditions else None

        results = self.client.query_points(
            collection_name=COLLECTION_REPO_DOCUMENTS,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "project_id": hit.payload.get("project_id"),
                "file_path": hit.payload.get("file_path"),
                "text": hit.payload.get("text"),
                "file_type": hit.payload.get("file_type"),
                "is_code": hit.payload.get("is_code"),
                "score": hit.score
            }
            for hit in results.points
        ]

    def get_project_documents(
        self,
        candidate_id: str,
        project_id: str,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get all stored documents for a specific project

        Args:
            candidate_id: Candidate identifier
            project_id: Project identifier
            limit: Max documents to return

        Returns:
            List of document metadata (without embeddings)
        """
        results = self.client.scroll(
            collection_name=COLLECTION_REPO_DOCUMENTS,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="candidate_id",
                        match=models.MatchValue(value=candidate_id)
                    ),
                    models.FieldCondition(
                        key="project_id",
                        match=models.MatchValue(value=project_id)
                    )
                ]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                "file_path": point.payload.get("file_path"),
                "file_type": point.payload.get("file_type"),
                "is_code": point.payload.get("is_code"),
                "text_preview": point.payload.get("text", "")[:200]
            }
            for point in results[0]
        ]

    def delete_project_documents(self, candidate_id: str, project_id: str):
        """Delete all repository documents for a specific project"""
        self.client.delete(
            collection_name=COLLECTION_REPO_DOCUMENTS,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="candidate_id",
                            match=models.MatchValue(value=candidate_id)
                        ),
                        models.FieldCondition(
                            key="project_id",
                            match=models.MatchValue(value=project_id)
                        )
                    ]
                )
            )
        )
        logger.info(f"Deleted repo documents for project: {project_id}")

    # =========================================================================
    # UNIFIED COLLECTION (All candidate data in one place)
    # =========================================================================

    def store_unified_biography(
        self,
        candidate_id: str,
        biography_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store biography in unified collection"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": None,
            "text": biography_text,
            "content_type": "biography",
            "tech_stack": [],
            "domains": [],
            "vetted_score": None,
            "readiness_level": None,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[PointStruct(
                id=point_id, vector=embedding, payload=payload)]
        )

        logger.info(f"Stored unified biography for candidate: {candidate_id}")
        return point_id

    def store_unified_blueprint(
        self,
        candidate_id: str,
        project_id: str,
        blueprint_text: str,
        embedding: List[float],
        tech_stack: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store blueprint in unified collection"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": blueprint_text,
            "content_type": "blueprint",
            "tech_stack": tech_stack or [],
            "domains": [],
            "vetted_score": None,
            "readiness_level": None,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[PointStruct(
                id=point_id, vector=embedding, payload=payload)]
        )

        logger.info(f"Stored unified blueprint for project: {project_id}")
        return point_id

    def store_unified_evidence(
        self,
        candidate_id: str,
        project_id: str,
        evidence_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store evidence in unified collection"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": evidence_text,
            "content_type": "evidence",
            "tech_stack": [],
            "domains": [],
            "vetted_score": None,
            "readiness_level": None,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[PointStruct(
                id=point_id, vector=embedding, payload=payload)]
        )

        logger.info(f"Stored unified evidence for project: {project_id}")
        return point_id

    def store_unified_report(
        self,
        candidate_id: str,
        project_id: str,
        report_text: str,
        embedding: List[float],
        vetted_score: Optional[int] = None,
        readiness_level: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store report in unified collection"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": project_id,
            "text": report_text,
            "content_type": "report",
            "tech_stack": [],
            "domains": [],
            "vetted_score": vetted_score,
            "readiness_level": readiness_level,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[PointStruct(
                id=point_id, vector=embedding, payload=payload)]
        )

        logger.info(f"Stored unified report for project: {project_id}")
        return point_id

    def store_unified_skills(
        self,
        candidate_id: str,
        skills_text: str,
        embedding: List[float],
        tech_stack: Optional[List[str]] = None,
        domains: Optional[List[str]] = None,
        freelance_opportunities: Optional[List[str]] = None,
        vetted_score: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store skills in unified collection"""
        point_id = str(uuid4())

        payload = {
            "candidate_id": candidate_id,
            "project_id": None,
            "text": skills_text,
            "content_type": "skills",
            "tech_stack": tech_stack or [],
            "domains": domains or [],
            "freelance_opportunities": freelance_opportunities or [],
            "vetted_score": vetted_score,
            "readiness_level": None,
            **(metadata or {})
        }

        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[PointStruct(
                id=point_id, vector=embedding, payload=payload)]
        )

        logger.info(f"Stored unified skills for candidate: {candidate_id}")
        return point_id

    def search_unified(
        self,
        query_embedding: List[float],
        limit: int = 20,
        score_threshold: float = 0.7,
        candidate_id: Optional[str] = None,
        project_id: Optional[str] = None,
        content_types: Optional[List[str]] = None,
        tech_stack_filter: Optional[List[str]] = None,
        domains_filter: Optional[List[str]] = None,
        min_vetted_score: Optional[int] = None,
        readiness_level: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search across all candidate data in the unified collection

        Args:
            query_embedding: Query vector
            limit: Max results
            score_threshold: Minimum similarity score
            candidate_id: Filter by specific candidate
            project_id: Filter by specific project
            content_types: Filter by content types (biography, blueprint, evidence, report, skills)
            tech_stack_filter: Filter by technologies
            domains_filter: Filter by domains
            min_vetted_score: Filter by minimum vetted score
            readiness_level: Filter by readiness level

        Returns:
            List of matching results with scores across all content types
        """
        must_conditions = []

        if candidate_id:
            must_conditions.append(
                models.FieldCondition(
                    key="candidate_id",
                    match=models.MatchValue(value=candidate_id)
                )
            )

        if project_id:
            must_conditions.append(
                models.FieldCondition(
                    key="project_id",
                    match=models.MatchValue(value=project_id)
                )
            )

        if content_types:
            must_conditions.append(
                models.FieldCondition(
                    key="content_type",
                    match=models.MatchAny(any=content_types)
                )
            )

        if tech_stack_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="tech_stack",
                    match=models.MatchAny(any=tech_stack_filter)
                )
            )

        if domains_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="domains",
                    match=models.MatchAny(any=domains_filter)
                )
            )

        if min_vetted_score is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="vetted_score",
                    range=models.Range(gte=min_vetted_score)
                )
            )

        if readiness_level:
            must_conditions.append(
                models.FieldCondition(
                    key="readiness_level",
                    match=models.MatchValue(value=readiness_level)
                )
            )

        query_filter = models.Filter(
            must=must_conditions) if must_conditions else None

        results = self.client.query_points(
            collection_name=COLLECTION_UNIFIED,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "project_id": hit.payload.get("project_id"),
                "content_type": hit.payload.get("content_type"),
                "text": hit.payload.get("text"),
                "tech_stack": hit.payload.get("tech_stack"),
                "domains": hit.payload.get("domains"),
                "vetted_score": hit.payload.get("vetted_score"),
                "readiness_level": hit.payload.get("readiness_level"),
                "score": hit.score
            }
            for hit in results.points
        ]

    # =========================================================================
    # UNIFIED PROFILE STORAGE (Combined candidate data in one collection)
    # =========================================================================
    
    def store_unified_profile(
        self,
        candidate_id: str,
        content_type: str,
        text: str,
        embedding: List[float],
        project_id: Optional[str] = None,
        tech_stack: Optional[List[str]] = None,
        domains: Optional[List[str]] = None,
        vetted_score: Optional[int] = None,
        readiness_level: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store a unified profile entry for a candidate.
        This collection combines all candidate data types for unified search.
        
        Args:
            candidate_id: Candidate identifier
            content_type: One of: biography, blueprint, evidence, report, skills
            text: The content text
            embedding: Vector embedding
            project_id: Project ID (for project-level content)
            tech_stack: List of technologies
            domains: Industry domains
            vetted_score: Overall candidate score
            readiness_level: Readiness level enum
            metadata: Additional metadata
            
        Returns:
            Point ID
        """
        point_id = str(uuid4())
        
        payload = {
            "candidate_id": candidate_id,
            "content_type": content_type,
            "text": text,
            "project_id": project_id,
            "tech_stack": tech_stack or [],
            "domains": domains or [],
            "vetted_score": vetted_score,
            "readiness_level": readiness_level,
            **(metadata or {})
        }
        
        self.client.upsert(
            collection_name=COLLECTION_UNIFIED,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )
        
        logger.info(f"Stored unified profile ({content_type}) for candidate: {candidate_id}")
        return point_id

    def get_candidate_unified_profile(
        self,
        candidate_id: str,
        content_types: Optional[List[str]] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get all unified data for a specific candidate

        Args:
            candidate_id: Candidate identifier
            content_types: Optional filter by content types
            limit: Max results

        Returns:
            List of all candidate data from unified collection
        """
        must_conditions = [
            models.FieldCondition(
                key="candidate_id",
                match=models.MatchValue(value=candidate_id)
            )
        ]

        if content_types:
            must_conditions.append(
                models.FieldCondition(
                    key="content_type",
                    match=models.MatchAny(any=content_types)
                )
            )

        results = self.client.scroll(
            collection_name=COLLECTION_UNIFIED,
            scroll_filter=models.Filter(must=must_conditions),
            limit=limit,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                "candidate_id": point.payload.get("candidate_id"),
                "project_id": point.payload.get("project_id"),
                "content_type": point.payload.get("content_type"),
                "text": point.payload.get("text"),
                "tech_stack": point.payload.get("tech_stack"),
                "domains": point.payload.get("domains"),
                "vetted_score": point.payload.get("vetted_score"),
                "readiness_level": point.payload.get("readiness_level")
            }
            for point in results[0]
            if point.payload.get("candidate_id") == candidate_id
        ]

    def delete_unified_candidate(self, candidate_id: str):
        """Delete all unified data for a candidate"""
        self.client.delete(
            collection_name=COLLECTION_UNIFIED,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="candidate_id",
                            match=models.MatchValue(value=candidate_id)
                        )
                    ]
                )
            )
        )
        logger.info(f"Deleted unified profile for candidate: {candidate_id}")

    def delete_unified_project(self, candidate_id: str, project_id: str):
        """Delete all unified data for a specific project"""
        self.client.delete(
            collection_name=COLLECTION_UNIFIED,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="candidate_id",
                            match=models.MatchValue(value=candidate_id)
                        ),
                        models.FieldCondition(
                            key="project_id",
                            match=models.MatchValue(value=project_id)
                        )
                    ]
                )
            )
        )
        logger.info(f"Deleted unified data for project: {project_id}")

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def _build_filter(self, filters: Dict[str, Any]) -> models.Filter:
        """Build Qdrant filter from dictionary"""
        conditions = []

        for key, value in filters.items():
            if isinstance(value, list):
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=value)
                    )
                )
            else:
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value)
                    )
                )

        return models.Filter(must=conditions)

    def delete_candidate_embeddings(self, candidate_id: str):
        """Delete all embeddings for a candidate"""
        collections = [
            COLLECTION_BIOGRAPHY,
            COLLECTION_BLUEPRINTS,
            COLLECTION_EVIDENCE,
            COLLECTION_REPORTS,
            COLLECTION_SKILLS,
            COLLECTION_REPO_DOCUMENTS,
            COLLECTION_UNIFIED
        ]

        for collection in collections:
            self.client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="candidate_id",
                                match=models.MatchValue(value=candidate_id)
                            )
                        ]
                    )
                )
            )

        logger.info(f"Deleted all embeddings for candidate: {candidate_id}")

    def update_candidate_metadata(self, candidate_id: str, metadata: Dict[str, Any]):
        """
        Update metadata (payload) for all points belonging to a candidate 
        across all collections. Useful for syncing profile changes like 
        hourly rate or availability.
        """
        collections = [
            COLLECTION_BIOGRAPHY,
            COLLECTION_BLUEPRINTS,
            COLLECTION_EVIDENCE,
            COLLECTION_REPORTS,
            COLLECTION_SKILLS,
            COLLECTION_REPO_DOCUMENTS,
            COLLECTION_UNIFIED
        ]

        for collection in collections:
            try:
                self.client.set_payload(
                    collection_name=collection,
                    payload=metadata,
                    points=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="candidate_id",
                                match=models.MatchValue(value=candidate_id)
                            )
                        ]
                    )
                )
            except Exception as e:
                logger.error(f"Failed to update metadata in {collection}: {e}")
        
        logger.info(f"Updated metadata for candidate: {candidate_id} in all collections")

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics for all collections"""
        stats = {}
        collections = [
            COLLECTION_BIOGRAPHY,
            COLLECTION_BLUEPRINTS,
            COLLECTION_EVIDENCE,
            COLLECTION_REPORTS,
            COLLECTION_SKILLS,
            COLLECTION_REPO_DOCUMENTS,
            COLLECTION_UNIFIED
        ]

        for collection in collections:
            info = self.client.get_collection(collection)
            stats[collection] = {
                "vectors_count": info.vectors_count,
                "points_count": info.points_count
            }

        return stats


# ============================================================================
# SEMANTIC SEARCH HELPER CLASS
# ============================================================================

class SemanticSearch:
    """
    High-level semantic search interface for Vetted.ai

    Provides easy-to-use methods for common search patterns:
    - Find similar candidates
    - Match candidates to job requirements
    - Search code across all repositories
    """

    def __init__(self, qdrant_client: QdrantVectorDB = None, embedder=None):
        """
        Initialize semantic search

        Args:
            qdrant_client: Optional Qdrant client (creates new if not provided)
            embedder: Optional embedder function (loads default if not provided)
        """
        self.vector_db = qdrant_client or get_qdrant_client()
        self._embedder = embedder

    @property
    def embedder(self):
        """Lazy load embedder"""
        if self._embedder is None:
            try:
                from api.tools.embedder import get_embedder
                self._embedder = get_embedder(embedder_type="ollama")
            except ImportError:
                raise ImportError(
                    "Embedder not available - install api.tools.embedder")
        return self._embedder

    def _get_embedding(self, text: str, task_type: str = "SEMANTIC_SIMILARITY") -> List[float]:
        """Get embedding for text"""
        # result = self.embedder(text, model_kwargs={"task_type": task_type})
        prefixed_text = f"{task_type}: {text}"
        result = self.embedder(prefixed_text)
        if hasattr(result, 'data'):
            return result.data[0].embedding if hasattr(result.data[0], 'embedding') else list(result.data)
        return result

    def find_similar_candidates(
        self,
        query: str,
        limit: int = 10,
        min_score: float = 0.7,
        min_vetted_score: int = None,
        tech_stack: List[str] = None,
        domains: List[str] = None,
        # task_type: str = "SEMANTIC_SIMILARITY"
        task_type: str = "search_query"

    ) -> List[Dict[str, Any]]:
        """
        Find candidates similar to a text query (job description, skill requirements, etc.)

        Uses the combined skills embedding for best matching results.

        Args:
            query: Text describing ideal candidate or job requirements
            limit: Max results
            min_score: Minimum cosine similarity (0-1)
            min_vetted_score: Filter by minimum vetted score
            tech_stack: Filter by required technologies
            domains: Filter by required domains

        Returns:
            List of matching candidates with similarity scores
        """
        query_embedding = self._get_embedding(query, task_type=task_type)

        return self.vector_db.search_candidates_by_skills(
            query_embedding=query_embedding,
            limit=limit,
            score_threshold=min_score,
            tech_stack_filter=tech_stack,
            domains_filter=domains,
            min_vetted_score=min_vetted_score
        )

    def find_similar_code(
        self,
        query: str,
        limit: int = 10,
        min_score: float = 0.7,
        candidate_id: str = None,
        project_id: str = None,
        file_type: str = None,
        # task_type: str = "RETRIEVAL_QUERY"
        task_type: str = "search_query"

    ) -> List[Dict[str, Any]]:
        """
        Find similar code snippets across all repositories

        Useful for:
        - Finding code patterns
        - Checking how candidates solve similar problems
        - Code deduplication

        Args:
            query: Code snippet or description of what you're looking for
            limit: Max results
            min_score: Minimum cosine similarity
            candidate_id: Optional filter by candidate
            project_id: Optional filter by project
            file_type: Optional filter by file type (py, js, etc.)

        Returns:
            List of matching code snippets with scores
        """
        query_embedding = self._get_embedding(query, task_type=task_type)

        return self.vector_db.search_repo_documents(
            query_embedding=query_embedding,
            limit=limit,
            score_threshold=min_score,
            candidate_id=candidate_id,
            project_id=project_id,
            file_type=file_type
        )

    def find_candidates_by_project_type(
        self,
        project_type: str,
        complexity: str = None,
        min_vetted_score: int = 60,
        limit: int = 20,
        # task_type: str = "SEMANTIC_SIMILARITY"
        task_type: str = "search_query"

    ) -> List[Dict[str, Any]]:
        """
        Find candidates who can deliver a specific type of project

        Args:
            project_type: Type of project (e.g., "REST API", "React dashboard")
            complexity: Optional complexity filter ("simple", "medium", "complex")
            min_vetted_score: Minimum score
            limit: Max results

        Returns:
            Matching candidates
        """
        query = f"Can deliver {project_type} projects"
        if complexity:
            query += f" at {complexity} complexity level"

        return self.find_similar_candidates(
            query=query,
            limit=limit,
            min_vetted_score=min_vetted_score,
            task_type=task_type
        )


def get_semantic_search() -> SemanticSearch:
    """Get semantic search instance"""
    return SemanticSearch()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_qdrant_client() -> QdrantVectorDB:
    """Get or create Qdrant client instance"""
    return QdrantVectorDB()


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    print("Qdrant Vector Database Client for Vetted.ai")
    print("=" * 50)
    print("\nEnvironment variables:")
    print("  - QDRANT_URL: Qdrant server URL (default: http://localhost:6333)")
    print("  - QDRANT_API_KEY: API key for Qdrant Cloud (optional)")
    print("\nCollections:")
    print(f"  - {COLLECTION_BIOGRAPHY}: Candidate biographies")
    print(f"  - {COLLECTION_BLUEPRINTS}: Project technical blueprints")
    print(f"  - {COLLECTION_EVIDENCE}: Project evidence analysis")
    print(f"  - {COLLECTION_REPORTS}: Project reports")
    print(f"  - {COLLECTION_SKILLS}: Combined skills for matching")
    print(f"  - {COLLECTION_REPO_DOCUMENTS}: Ingested repository files")
    print(f"  - {COLLECTION_UNIFIED}: All candidate data unified (biographies, blueprints, evidence, reports, skills)")
    print("\nUsage:")
    print("  from database.qdrant_client import get_qdrant_client")
    print("  vector_db = get_qdrant_client()")
    print("  vector_db.store_biography(candidate_id, text, embedding)")
    print("  vector_db.store_repo_documents(candidate_id, project_id, documents)")
    print("\nUnified Collection Usage:")
    print("  vector_db.store_unified_biography(candidate_id, text, embedding)")
    print("  vector_db.store_unified_blueprint(candidate_id, project_id, text, embedding)")
    print(
        "  vector_db.search_unified(query_embedding, content_types=['biography', 'skills'])")
