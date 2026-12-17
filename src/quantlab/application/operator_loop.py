"""Opt-in chat-completions driver for local or hosted simulation operators."""

import json
from urllib.parse import urlsplit
from uuid import uuid4

import requests

from quantlab.application import simulation
from quantlab.domain.simulation import Control, Step
from quantlab.infrastructure.simulation import encode

INSTRUCTION = """You control one historical paper account. Use only the current observation.
You decide whether to act, how to manage risk and when to wake. An event can wake you early.
References are optional historical measurements, never orders or forecasts. You may ignore
or disagree with any of them, change tactics, or abstain. No reward for agreement or trading.
Market features describe 60 completed minutes, returns and costs are in basis points.
Analogues are individual past observations. Evidence compares one unit at next open through
horizon close against flat, including taker fees, slippage and funding, without leverage.
Return one JSON object with minutes, actions, reason and risk. Include only brief public
summaries. Optional interval, window, inquiry. Inquiry.show requests context for the NEXT
observation. Use minutes=0 with inquiry and no actions to consult at this instant.
Citations refer only to current IDs. Research is optional and forward only.
The host supplies round, key, actor, model. No tools or external data."""


def completion(endpoint, model, state, timeout, token=None):
    url = urlsplit(endpoint)
    if (
        not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))
        )
    ):
        raise ValueError("Expected HTTPS or local model endpoint")
    cap = state["config"]["relay"]["max_output_tokens"]
    schema = Step.model_json_schema()
    for name in ("round", "key", "actor", "model"):
        schema["properties"].pop(name)
    schema["required"] = ["minutes", "reason", "risk"]
    response = requests.post(
        endpoint,
        timeout=timeout,
        allow_redirects=False,
        headers={"Authorization": f"Bearer {token}"} if token else {},
        json=dict(
            model=model,
            max_tokens=cap,
            response_format={"type": "json_object"},
            messages=[
                dict(role="system", content=INSTRUCTION + "\n" + encode(schema)),
                dict(role="user", content=encode(state)),
            ],
        ),
    )
    if response.status_code != 200:
        raise ValueError("Model unavailable")
    data = response.json()
    if data.get("usage", {}).get("completion_tokens", 0) > cap:
        raise ValueError("Provider exceeded output cap")
    choice = data["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("Incomplete model decision")
    body = json.loads(choice["message"]["content"])
    if not isinstance(body, dict) or set(body) & {"round", "key", "actor", "model"}:
        raise ValueError("Invalid decision")
    return Step.model_validate(
        dict(**body, round=state["round"], actor="model", model=model, key=uuid4().hex)
    )


def run(root, sid, model, endpoint, timeout, rounds, token=None):
    state = simulation.inspect(root, sid)
    policy = state["config"].get("relay")
    if (
        not policy
        or model not in policy["models"]
        or state["owner"] != "model"
        or state["status"] != "active"
    ):
        raise ValueError("Require active relay session and registered model")
    for _ in range(rounds):
        try:
            request = completion(endpoint, model, state, timeout, token)
            state = simulation.apply(root, sid, request)
        except (
            ValueError,
            IndexError,
            KeyError,
            TypeError,
            AttributeError,
            requests.RequestException,
        ):
            # Never persist request headers, provider response text or endpoint details.
            state = simulation.apply(
                root,
                sid,
                Control(
                    action="pause",
                    actor="model",
                    model=model,
                    round=state["round"],
                    key=uuid4().hex,
                    reason="Model call or decision failed",
                    risk="Clock stopped",
                ),
            )
        if state["status"] != "active" or state["owner"] != "model":
            break
    return state
