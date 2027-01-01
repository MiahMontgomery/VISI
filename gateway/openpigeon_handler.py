"""Modular OpenPigeon payload decoder/encoder for turn-based iMessage games.

Scaffolds extensible game codecs (`TicTacToeCodec`, `CardGameCodec`, and
`GenericTurnGameCodec`) so incoming turn payloads can be decoded into a
structured `GameState`, routed to the active agent's LLM for move selection,
and encoded back into valid turn payloads.
"""

from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field

from brain.llm_client import LLMClient, extract_json_object
from core.persona_loader import PersonaConfig
from gateway.pool_solver import (
    BallGroup,
    BallState,
    PoolShot,
    compute_best_shot,
    default_rack,
    legal_target_ids,
    simulate_shot,
    solve_candidate_shots,
)

OPENPIGEON_BUNDLE_PREFIX = "com.openpigeon"
GAMEPIGEON_BUNDLE_IDS = (
    "com.gamerdelights.gamepigeon",
    "com.vitalii.gamepigeon",
)


class GameState(BaseModel):
    """Normalized representation of a turn-based game state."""

    game_type: str
    match_id: str = "match-0"
    turn_number: int = 1
    active_player: str = ""
    players: list[str] = Field(default_factory=list)
    board_or_state: dict[str, Any] = Field(default_factory=dict)
    legal_moves: list[str] = Field(default_factory=list)
    status: Literal["active", "won", "draw"] = "active"
    winner: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class GameMove(BaseModel):
    """Structured move decision produced by an LLM agent."""

    move: str
    reasoning: str = ""
    commentary: str = ""


def _decode_raw_payload_dict(raw_payload: dict[str, Any] | str) -> dict[str, Any]:
    """Normalize dict, JSON string, base64 JSON, or `openpigeon://` URL into a dict."""
    if isinstance(raw_payload, dict):
        if "payloadData" in raw_payload and isinstance(raw_payload["payloadData"], str):
            nested = _decode_raw_payload_dict(raw_payload["payloadData"])
            merged = {**raw_payload, **nested}
            return merged
        return dict(raw_payload)

    text = (raw_payload or "").strip()
    if text.startswith(("openpigeon://", "gamepigeon://", "imessage://", "https://messages.gamepigeon.com")):
        parsed = urlparse(text)
        qs = parse_qs(parsed.query)
        flat = {k: v[0] for k, v in qs.items() if v}
        if "data" in qs and qs["data"]:
            nested = _decode_raw_payload_dict(qs["data"][0])
            return {**flat, **nested}
        return flat

    # Try plain JSON first
    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    # Try base64-encoded JSON
    try:
        padded = text + "=" * (-len(text) % 4)
        decoded = base64.b64decode(padded.encode("ascii")).decode("utf-8")
        loaded = json.loads(decoded)
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:
        raise ValueError(f"Unable to decode OpenPigeon game payload: {exc}") from exc

    raise ValueError("Decoded OpenPigeon payload must be a JSON object.")


def _encode_payload_b64(data: dict[str, Any]) -> str:
    raw_json = json.dumps(data, separators=(",", ":"), sort_keys=True)
    return base64.b64encode(raw_json.encode("utf-8")).decode("ascii")


class GameCodec(ABC):
    """Abstract decoder/encoder for a specific OpenPigeon turn-based game."""

    game_type: str

    @abstractmethod
    def can_decode(self, payload: dict[str, Any]) -> bool:
        """Return True if this codec owns ``payload``."""

    @abstractmethod
    def decode(self, payload: dict[str, Any]) -> GameState:
        """Decode a normalized dict payload into a `GameState`."""

    @abstractmethod
    def apply_move(self, state: GameState, move: GameMove) -> GameState:
        """Apply ``move`` to ``state`` and return the updated `GameState`."""

    @abstractmethod
    def encode(self, state: GameState, last_move: GameMove | None = None) -> dict[str, Any]:
        """Encode ``state`` into an OpenPigeon-compatible turn payload dict."""


class TicTacToeCodec(GameCodec):
    """Turn-based 3x3 Tic-Tac-Toe codec."""

    game_type = "tictactoe"
    _WIN_LINES = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    )

    def can_decode(self, payload: dict[str, Any]) -> bool:
        gt = str(payload.get("game_type", "")).lower()
        return gt in {"tictactoe", "tic_tac_toe", "ttt"} or (
            isinstance(payload.get("board"), list) and len(payload["board"]) == 9
        )

    def decode(self, payload: dict[str, Any]) -> GameState:
        board = [str(cell or "") for cell in payload.get("board", [""] * 9)]
        if len(board) != 9:
            raise ValueError("TicTacToe board must have exactly 9 cells.")
        players = list(payload.get("players") or ["X", "O"])
        active = str(payload.get("active_player") or players[0])
        legal = [str(i) for i, cell in enumerate(board) if cell == ""]
        winner = self._check_winner(board)
        status: Literal["active", "won", "draw"] = "active"
        if winner:
            status = "won"
            legal = []
        elif not legal:
            status = "draw"

        return GameState(
            game_type=self.game_type,
            match_id=str(payload.get("match_id", "ttt-0")),
            turn_number=int(payload.get("turn_number", 1)),
            active_player=active,
            players=players,
            board_or_state={"board": board},
            legal_moves=legal,
            status=status,
            winner=winner,
        )

    def _check_winner(self, board: list[str]) -> str | None:
        for a, b, c in self._WIN_LINES:
            if board[a] and board[a] == board[b] == board[c]:
                return board[a]
        return None

    def apply_move(self, state: GameState, move: GameMove) -> GameState:
        board = list(state.board_or_state["board"])
        idx = int(move.move)
        if idx < 0 or idx >= 9 or board[idx] != "":
            raise ValueError(f"Illegal TicTacToe move index: {move.move!r}")

        mark = state.active_player or (state.players[0] if state.players else "X")
        board[idx] = mark
        winner = self._check_winner(board)
        remaining = [str(i) for i, cell in enumerate(board) if cell == ""]

        next_player = mark
        if len(state.players) >= 2:
            curr_idx = state.players.index(mark) if mark in state.players else 0
            next_player = state.players[(curr_idx + 1) % len(state.players)]

        status: Literal["active", "won", "draw"] = "active"
        if winner:
            status = "won"
            remaining = []
        elif not remaining:
            status = "draw"

        return state.model_copy(
            update={
                "turn_number": state.turn_number + 1,
                "active_player": next_player,
                "board_or_state": {"board": board},
                "legal_moves": remaining,
                "status": status,
                "winner": winner,
            }
        )

    def encode(self, state: GameState, last_move: GameMove | None = None) -> dict[str, Any]:
        inner = {
            "game_type": self.game_type,
            "match_id": state.match_id,
            "turn_number": state.turn_number,
            "active_player": state.active_player,
            "players": state.players,
            "board": state.board_or_state["board"],
            "status": state.status,
            "winner": state.winner,
            "last_move": last_move.move if last_move else None,
        }
        caption = (
            last_move.commentary
            if last_move and last_move.commentary
            else f"Turn {state.turn_number}: {state.status}"
        )
        return {
            "protocol": "openpigeon/v1",
            "balloonBundleId": f"{OPENPIGEON_BUNDLE_PREFIX}.tictactoe",
            "game_type": self.game_type,
            "payloadData": _encode_payload_b64(inner),
            "state": inner,
            "caption": caption,
        }


class CardGameCodec(GameCodec):
    """Turn-based card game codec (suit/rank matching, e.g., Crazy Eights / Uno-lite)."""

    game_type = "cards"

    def can_decode(self, payload: dict[str, Any]) -> bool:
        gt = str(payload.get("game_type", "")).lower()
        return gt in {"cards", "crazy_eights", "card_game"} or (
            isinstance(payload.get("hands"), dict) and "discard_top" in payload
        )

    @staticmethod
    def _card_parts(card: str) -> tuple[str, str]:
        cleaned = card.strip().upper()
        if len(cleaned) < 2:
            return cleaned, ""
        return cleaned[:-1], cleaned[-1]

    def _compute_legal_moves(self, hand: list[str], discard_top: str) -> list[str]:
        top_rank, top_suit = self._card_parts(discard_top)
        legal: list[str] = []
        for card in hand:
            rank, suit = self._card_parts(card)
            if rank == "8" or rank == top_rank or suit == top_suit:
                legal.append(card)
        legal.append("draw")
        return legal

    def decode(self, payload: dict[str, Any]) -> GameState:
        hands = {
            str(player): [str(c) for c in cards]
            for player, cards in (payload.get("hands") or {}).items()
        }
        players = list(payload.get("players") or list(hands.keys()))
        active = str(payload.get("active_player") or (players[0] if players else "player1"))
        discard_top = str(payload.get("discard_top") or "")
        deck_count = int(payload.get("deck_count", 0))
        legal = (
            self._compute_legal_moves(hands.get(active, []), discard_top)
            if payload.get("status", "active") == "active"
            else []
        )
        return GameState(
            game_type=self.game_type,
            match_id=str(payload.get("match_id", "cards-0")),
            turn_number=int(payload.get("turn_number", 1)),
            active_player=active,
            players=players,
            board_or_state={
                "hands": hands,
                "discard_top": discard_top,
                "deck_count": deck_count,
            },
            legal_moves=legal,
            status=payload.get("status", "active"),
            winner=payload.get("winner"),
        )

    def apply_move(self, state: GameState, move: GameMove) -> GameState:
        hands = {p: list(cards) for p, cards in state.board_or_state["hands"].items()}
        discard_top = str(state.board_or_state["discard_top"])
        deck_count = int(state.board_or_state.get("deck_count", 0))
        active = state.active_player
        active_hand = hands.setdefault(active, [])

        winner: str | None = None
        status: Literal["active", "won", "draw"] = "active"

        if move.move.lower() == "draw":
            if deck_count > 0:
                deck_count -= 1
                active_hand.append("DRAW_CARD")
        else:
            if move.move not in active_hand:
                raise ValueError(f"Card {move.move!r} not in {active}'s hand.")
            active_hand.remove(move.move)
            discard_top = move.move
            if len(active_hand) == 0:
                winner = active
                status = "won"

        next_player = active
        if len(state.players) >= 2:
            idx = state.players.index(active) if active in state.players else 0
            next_player = state.players[(idx + 1) % len(state.players)]

        next_legal = (
            self._compute_legal_moves(hands.get(next_player, []), discard_top)
            if status == "active"
            else []
        )
        return state.model_copy(
            update={
                "turn_number": state.turn_number + 1,
                "active_player": next_player,
                "board_or_state": {
                    "hands": hands,
                    "discard_top": discard_top,
                    "deck_count": deck_count,
                },
                "legal_moves": next_legal,
                "status": status,
                "winner": winner,
            }
        )

    def encode(self, state: GameState, last_move: GameMove | None = None) -> dict[str, Any]:
        inner = {
            "game_type": self.game_type,
            "match_id": state.match_id,
            "turn_number": state.turn_number,
            "active_player": state.active_player,
            "players": state.players,
            "hands": state.board_or_state["hands"],
            "discard_top": state.board_or_state["discard_top"],
            "deck_count": state.board_or_state["deck_count"],
            "status": state.status,
            "winner": state.winner,
            "last_move": last_move.move if last_move else None,
        }
        caption = (
            last_move.commentary
            if last_move and last_move.commentary
            else f"Played {last_move.move}" if last_move else f"Turn {state.turn_number}"
        )
        return {
            "protocol": "openpigeon/v1",
            "balloonBundleId": f"{OPENPIGEON_BUNDLE_PREFIX}.cards",
            "game_type": self.game_type,
            "payloadData": _encode_payload_b64(inner),
            "state": inner,
            "caption": caption,
        }


class GenericTurnGameCodec(GameCodec):
    """Fallback codec for arbitrary OpenPigeon JSON/base64 game payloads."""

    game_type = "generic"

    def can_decode(self, payload: dict[str, Any]) -> bool:
        return isinstance(payload, dict)

    def decode(self, payload: dict[str, Any]) -> GameState:
        return GameState(
            game_type=str(payload.get("game_type", self.game_type)),
            match_id=str(payload.get("match_id", "generic-0")),
            turn_number=int(payload.get("turn_number", 1)),
            active_player=str(payload.get("active_player", "")),
            players=list(payload.get("players") or []),
            board_or_state=dict(payload.get("state") or payload),
            legal_moves=[str(m) for m in (payload.get("legal_moves") or [])],
            status=payload.get("status", "active"),
            winner=payload.get("winner"),
        )

    def apply_move(self, state: GameState, move: GameMove) -> GameState:
        updated_state = dict(state.board_or_state)
        updated_state["last_move"] = move.move
        return state.model_copy(
            update={
                "turn_number": state.turn_number + 1,
                "board_or_state": updated_state,
            }
        )

    def encode(self, state: GameState, last_move: GameMove | None = None) -> dict[str, Any]:
        inner = {
            "game_type": state.game_type,
            "match_id": state.match_id,
            "turn_number": state.turn_number,
            "active_player": state.active_player,
            "players": state.players,
            "state": state.board_or_state,
            "status": state.status,
            "winner": state.winner,
            "last_move": last_move.move if last_move else None,
        }
        return {
            "protocol": "openpigeon/v1",
            "balloonBundleId": f"{OPENPIGEON_BUNDLE_PREFIX}.{state.game_type}",
            "game_type": state.game_type,
            "payloadData": _encode_payload_b64(inner),
            "state": inner,
            "caption": (
                last_move.commentary if last_move and last_move.commentary else f"Turn {state.turn_number}"
            ),
        }


class EightBallPoolCodec(GameCodec):
    """Turn-based 8-Ball Pool codec powered by the 2D physics solver."""

    game_type = "8ball"
    WIRE_FIELD_MAP: dict[str, tuple[str, ...]] = {
        "match_id": ("match_id", "matchid"),
        "turn_number": ("turn_number", "turn"),
        "game_type": ("game_type", "game"),
        "balls": ("balls",),
        "players": ("players",),
        "active_player": ("active_player",),
        "groups": ("groups",),
        "ball_in_hand": ("ball_in_hand",),
    }

    @staticmethod
    def _pick(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
        for key in keys:
            if key in payload and payload[key] is not None:
                return payload[key]
        return default

    def can_decode(self, payload: dict[str, Any]) -> bool:
        gt = str(self._pick(payload, "game_type", "game", default="")).lower()
        if gt in {"8ball", "8_ball", "pool", "eight_ball"}:
            return True
        balls = payload.get("balls")
        if isinstance(balls, list) and balls and isinstance(balls[0], dict) and "x" in balls[0]:
            return True
        bundle = str(payload.get("balloonBundleId") or "").lower()
        return any(tok in bundle for tok in ("8ball", "pool", "gamepigeon")) and (
            "balls" in payload or "groups" in payload
        )

    def decode(self, payload: dict[str, Any]) -> GameState:
        raw_balls = payload.get("balls")
        if not raw_balls or raw_balls == "standard":
            balls = default_rack()
        else:
            balls = [
                b if isinstance(b, BallState) else BallState.model_validate(b)
                for b in raw_balls
            ]

        players = [str(p) for p in (payload.get("players") or ["player1", "player2"])]
        active = str(payload.get("active_player") or players[0])
        raw_groups = payload.get("groups") or {}
        groups: dict[str, BallGroup] = {}
        for p in players:
            g = raw_groups.get(p, "open")
            groups[p] = g if g in {"open", "solids", "stripes"} else "open"

        ball_in_hand = bool(payload.get("ball_in_hand", False))
        status: Literal["active", "won", "draw"] = payload.get("status", "active")
        winner = payload.get("winner")
        wire_bundle = str(payload.get("balloonBundleId") or f"{OPENPIGEON_BUNDLE_PREFIX}.8ball")
        match_id = str(self._pick(payload, "match_id", "matchid", default="pool-0"))
        turn_number = int(self._pick(payload, "turn_number", "turn", default=1))

        candidates: list[dict[str, Any]] = []
        legal_moves: list[str] = []
        if status == "active":
            solved = solve_candidate_shots(
                balls,
                player_group=groups.get(active, "open"),
                ball_in_hand=ball_in_hand,
            )
            candidates = [c.model_dump() for c in solved]
            legal_moves = [c.shot_id for c in solved]

        return GameState(
            game_type=self.game_type,
            match_id=match_id,
            turn_number=turn_number,
            active_player=active,
            players=players,
            board_or_state={
                "balls": [b.model_dump() for b in balls],
                "groups": groups,
                "ball_in_hand": ball_in_hand,
                "candidate_shots": candidates,
                "last_shot": payload.get("last_shot"),
            },
            legal_moves=legal_moves,
            status=status,
            winner=winner,
            raw_metadata={"wire_bundle_id": wire_bundle},
        )

    def apply_move(self, state: GameState, move: GameMove) -> GameState:
        data = state.board_or_state
        before_balls = [BallState.model_validate(b) for b in data["balls"]]
        groups: dict[str, BallGroup] = dict(data.get("groups") or {})
        candidates = list(data.get("candidate_shots") or [])
        chosen_raw = next((c for c in candidates if c["shot_id"] == move.move), None)
        if chosen_raw is None:
            raise ValueError(f"Illegal 8-Ball shot id: {move.move!r}")

        chosen_shot = PoolShot.model_validate(chosen_raw)
        sim = simulate_shot(before_balls, chosen_shot)

        active = state.active_player
        opponent = (
            next((p for p in state.players if p != active), active)
            if len(state.players) >= 2
            else active
        )
        active_group: BallGroup = groups.get(active, "open")
        legal_before = set(legal_target_ids(before_balls, active_group))

        next_balls = [b.model_copy(deep=True) for b in sim.balls]
        next_status: Literal["active", "won", "draw"] = "active"
        winner: str | None = None
        next_player = opponent
        next_ball_in_hand = False

        # Assign solids/stripes on an open table after a clean non-8 pocket
        if active_group == "open" and not sim.scratched:
            first_obj = next((bid for bid in sim.pocketed_balls if bid not in (0, 8)), None)
            if first_obj is not None:
                if 1 <= first_obj <= 7:
                    groups[active] = "solids"
                    groups[opponent] = "stripes"
                elif 9 <= first_obj <= 15:
                    groups[active] = "stripes"
                    groups[opponent] = "solids"
                active_group = groups[active]

        if 8 in sim.pocketed_balls:
            next_status = "won"
            if 8 in legal_before and not sim.scratched:
                winner = active
            else:
                winner = opponent
        elif sim.scratched:
            # Reset cue ball to head spot with ball in hand for opponent
            for b in next_balls:
                if b.id == 0:
                    b.pocketed = False
                    b.x = 0.5
                    b.y = 0.5
            next_player = opponent
            next_ball_in_hand = True
        else:
            pocketed_legal = any(bid in legal_before for bid in sim.pocketed_balls)
            if pocketed_legal:
                next_player = active
            else:
                next_player = opponent

        next_candidates: list[dict[str, Any]] = []
        next_legal: list[str] = []
        if next_status == "active":
            solved = solve_candidate_shots(
                next_balls,
                player_group=groups.get(next_player, "open"),
                ball_in_hand=next_ball_in_hand,
            )
            next_candidates = [c.model_dump() for c in solved]
            next_legal = [c.shot_id for c in solved]

        last_shot = {
            "shot_id": chosen_shot.shot_id,
            "shot_type": chosen_shot.shot_type,
            "target_ball": chosen_shot.target_ball,
            "pocket": chosen_shot.pocket,
            "angle_rad": chosen_shot.angle_rad,
            "angle_deg": chosen_shot.angle_deg,
            "power": chosen_shot.power,
            "spin_x": chosen_shot.spin_x,
            "spin_y": chosen_shot.spin_y,
            "cue_x": chosen_shot.cue_x,
            "cue_y": chosen_shot.cue_y,
            "pocketed_balls": sim.pocketed_balls,
            "scratched": sim.scratched,
            "first_contact_ball": sim.first_contact_ball,
        }

        return state.model_copy(
            update={
                "turn_number": state.turn_number + 1,
                "active_player": next_player,
                "board_or_state": {
                    "balls": [b.model_dump() for b in next_balls],
                    "groups": groups,
                    "ball_in_hand": next_ball_in_hand,
                    "candidate_shots": next_candidates,
                    "last_shot": last_shot,
                },
                "legal_moves": next_legal,
                "status": next_status,
                "winner": winner,
            }
        )

    def encode(self, state: GameState, last_move: GameMove | None = None) -> dict[str, Any]:
        data = state.board_or_state
        inner = {
            "game_type": self.game_type,
            "match_id": state.match_id,
            "turn_number": state.turn_number,
            "active_player": state.active_player,
            "players": state.players,
            "balls": data["balls"],
            "groups": data.get("groups") or {},
            "ball_in_hand": bool(data.get("ball_in_hand", False)),
            "last_shot": data.get("last_shot"),
            "status": state.status,
            "winner": state.winner,
        }
        b64 = _encode_payload_b64(inner)
        wire_bundle = str(
            state.raw_metadata.get("wire_bundle_id") or f"{OPENPIGEON_BUNDLE_PREFIX}.8ball"
        )
        url = (
            f"imessage://gamepigeon?game=8ball&matchid={state.match_id}"
            f"&turn={state.turn_number}&data={b64}"
        )
        caption = (
            last_move.commentary
            if last_move and last_move.commentary
            else f"8-Ball turn {state.turn_number}: {state.status}"
        )
        return {
            "protocol": "openpigeon/v1",
            "balloonBundleId": wire_bundle,
            "game_type": self.game_type,
            "url": url,
            "payloadData": b64,
            "state": inner,
            "caption": caption,
        }


class OpenPigeonHandler:
    """Routes incoming OpenPigeon / GamePigeon turn payloads through codecs and the LLM."""

    def __init__(self, codecs: list[GameCodec] | None = None) -> None:
        self.codecs: list[GameCodec] = codecs or [
            EightBallPoolCodec(),
            TicTacToeCodec(),
            CardGameCodec(),
            GenericTurnGameCodec(),
        ]

    def register_codec(self, codec: GameCodec, prepend: bool = True) -> None:
        if prepend:
            self.codecs.insert(0, codec)
        else:
            self.codecs.append(codec)

    def is_game_payload(
        self,
        balloon_bundle_id: str | None = None,
        payload_data: Any = None,
        text: str | None = None,
    ) -> bool:
        bundle = (balloon_bundle_id or "").lower()
        if (
            bundle.startswith(OPENPIGEON_BUNDLE_PREFIX)
            or "openpigeon" in bundle
            or "gamepigeon" in bundle
            or "gamerdelights" in bundle
        ):
            return True
        if isinstance(payload_data, dict):
            if str(payload_data.get("protocol", "")).startswith("openpigeon"):
                return True
            gt = str(payload_data.get("game_type") or payload_data.get("game") or "").lower()
            if gt in {"8ball", "8_ball", "pool", "eight_ball"}:
                return True
        if isinstance(text, str):
            stripped = text.strip().lower()
            if stripped.startswith(("openpigeon://", "gamepigeon://", "imessage://gamepigeon")):
                return True
        return False

    def _select_codec(self, payload: dict[str, Any]) -> GameCodec:
        for codec in self.codecs:
            if codec.can_decode(payload):
                return codec
        raise ValueError(f"No OpenPigeon codec registered for payload: {payload}")

    def decode_payload(self, raw_payload: dict[str, Any] | str) -> tuple[GameCodec, GameState]:
        normalized = _decode_raw_payload_dict(raw_payload)
        codec = self._select_codec(normalized)
        return codec, codec.decode(normalized)

    async def handle_turn(
        self,
        raw_payload: dict[str, Any] | str,
        persona: PersonaConfig,
        llm_client: LLMClient,
    ) -> tuple[dict[str, Any], GameState, GameMove]:
        """Decode game state, select a legal move via the LLM, and encode the next turn."""
        codec, state = self.decode_payload(raw_payload)

        if state.status != "active" or not state.legal_moves:
            encoded = codec.encode(state, last_move=None)
            return encoded, state, GameMove(move="", commentary="Game is already complete.")

        if state.game_type == "8ball":
            data = state.board_or_state
            groups = data.get("groups") or {}
            my_group = groups.get(state.active_player, "open")
            active_balls = [b for b in data.get("balls", []) if not b.get("pocketed")]
            solids_left = sum(1 for b in active_balls if 1 <= b["id"] <= 7)
            stripes_left = sum(1 for b in active_balls if 9 <= b["id"] <= 15)
            shot_lines = "\n".join(
                f"- {c['shot_id']}: {c['description']} (confidence={c['confidence']:.2f})"
                for c in data.get("candidate_shots", [])
            )
            prompt = (
                f"You are playing 8-Ball Pool over iMessage.\n"
                f"Match ID: {state.match_id} | Turn: {state.turn_number}\n"
                f"Your slot: {state.active_player} | Group: {my_group} | "
                f"Ball in hand: {data.get('ball_in_hand', False)}\n"
                f"Remaining: solids={solids_left}, stripes={stripes_left}\n"
                f"Physics-verified candidate shots:\n{shot_lines}\n\n"
                "Choose the smartest legal shot_id and add playful commentary. Return ONLY JSON:\n"
                '{"move": "<shot_id>", "reasoning": "<brief strategy>", "commentary": "<short playful chat line>"}'
            )
        else:
            prompt = (
                f"You are playing a turn-based game ({state.game_type}).\n"
                f"Match ID: {state.match_id} | Turn: {state.turn_number}\n"
                f"Your player slot: {state.active_player}\n"
                f"State JSON:\n{json.dumps(state.board_or_state, indent=2)}\n"
                f"Legal moves: {json.dumps(state.legal_moves)}\n\n"
                "Select the best legal move. Return ONLY JSON:\n"
                '{"move": "<one legal move>", "reasoning": "<brief reason>", "commentary": "<short playful chat line>"}'
            )

        raw_reply = await llm_client.chat_completion(
            messages=[
                {"role": "system", "content": persona.render_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        parsed = extract_json_object(raw_reply) or {}
        candidate_move = str(parsed.get("move", "")).strip()

        if candidate_move not in state.legal_moves:
            # Safe deterministic fallback keeps the game turn valid
            candidate_move = state.legal_moves[0]

        chosen = GameMove(
            move=candidate_move,
            reasoning=str(parsed.get("reasoning", "")).strip(),
            commentary=str(parsed.get("commentary", "")).strip(),
        )
        next_state = codec.apply_move(state, chosen)
        encoded = codec.encode(next_state, last_move=chosen)
        return encoded, next_state, chosen
