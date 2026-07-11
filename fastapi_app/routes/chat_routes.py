import json
import logging
from datetime import datetime
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict, List
from database.supabase_client import SupabaseClient
from auth.dependencies import authenticate_websocket

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ws", tags=["chat"])

class ConnectionManager:
    def __init__(self):
        # Stores active connections: { "match_id": [WebSocket, WebSocket] }
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, match_id: str):
        await websocket.accept()
        if match_id not in self.active_connections:
            self.active_connections[match_id] = []
        self.active_connections[match_id].append(websocket)
        logger.info(f"User connected to chat {match_id}")

    def disconnect(self, websocket: WebSocket, match_id: str):
        if match_id in self.active_connections:
            self.active_connections[match_id].remove(websocket)
            if not self.active_connections[match_id]:
                del self.active_connections[match_id]

    async def broadcast(self, message: dict, match_id: str):
        if match_id in self.active_connections:
            for connection in self.active_connections[match_id]:
                await connection.send_json(message)

manager = ConnectionManager()

@router.websocket("/chat/{match_id}")
async def websocket_chat(websocket: WebSocket, match_id: str):
    user = await authenticate_websocket(websocket)
    if user is None:
        await websocket.accept()
        await websocket.close(code=1008)  # policy violation
        return

    await manager.connect(websocket, match_id)
    db = SupabaseClient()
    
    try:
        while True:
            # 1. Wait for a message from the frontend
            data = await websocket.receive_text()
            payload = json.loads(data)
            
            sender_id = payload.get("sender_id")
            receiver_id = payload.get("receiver_id")
            content = payload.get("content")
            
            # 2. Save to Supabase for permanent history
            try:
                db.client.from_("messages").insert({
                    "match_id": match_id,
                    "sender_id": sender_id,
                    "receiver_id": receiver_id,
                    "content": content
                }).execute()
            except Exception as e:
                logger.error(f"Failed to save message to DB: {e}")

            # 3. Broadcast the message to the other person in real-time
            broadcast_msg = {
                "match_id": match_id,
                "sender_id": sender_id,
                "content": content,
                "created_at": datetime.utcnow().isoformat()
            }
            await manager.broadcast(broadcast_msg, match_id)
            
    except WebSocketDisconnect:
        manager.disconnect(websocket, match_id)
        logger.info(f"User disconnected from {match_id}")
