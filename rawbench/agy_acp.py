#!/usr/bin/env python3
"""One agy call through the Agent Client Protocol server, for prompts with images.

agy print mode takes text only (its stream-json input rejects any block that is not text), while `agy acp`
accepts image blocks in session/prompt. This script sends the prompt on stdin with the images attached, refuses
every request the agent makes (permissions, files, terminals) and prints NDJSON in the form rawbench reads from
agy print mode: one {"step_update": ...} per tool event and a final {"result": ...} with the response, usage,
turn count and error.

Usage: agy_acp.py --model gemini-4-neon-medium [--image PATH ...] [--timeout SECONDS] < prompt
"""

import argparse
import base64
import json
import mimetypes
import os
import queue
import subprocess
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("RAWBENCH_DIRECT_TIMEOUT", "300")))
    args = parser.parse_args()
    prompt = sys.stdin.read()
    blocks = [{"type": "text", "text": prompt}]
    for path in args.image:
        media = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as stream:
            blocks.append({"type": "image", "mimeType": media, "data": base64.b64encode(stream.read()).decode()})

    process = subprocess.Popen(["agy", "acp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, bufsize=1, cwd=os.getcwd())
    inbox, errors = queue.Queue(), []

    def read_stdout():
        for line in process.stdout:
            try:
                inbox.put(json.loads(line))
            except ValueError:
                continue
        inbox.put(None)

    def read_stderr():
        for line in process.stderr:
            errors.append(line.rstrip())

    threading.Thread(target=read_stdout, daemon=True).start()
    threading.Thread(target=read_stderr, daemon=True).start()
    deadline = time.monotonic() + args.timeout
    counter = [0]
    chunks, tool_ids, usage = [], {}, {}

    def emit(event):
        print(json.dumps(event), flush=True)

    def write(message):
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    def request(method, params):
        counter[0] += 1
        write({"jsonrpc": "2.0", "id": counter[0], "method": method, "params": params})
        number = counter[0]
        while time.monotonic() < deadline:
            try:
                message = inbox.get(timeout=1)
            except queue.Empty:
                continue
            if message is None:
                raise RuntimeError("agy acp closed its output")
            if message.get("method") == "session/update":
                update = message.get("params", {}).get("update", {})
                kind = update.get("sessionUpdate")
                if kind == "agent_message_chunk":
                    content = update.get("content") or {}
                    if content.get("type") == "text":
                        chunks.append(content.get("text", ""))
                elif kind in ("tool_call", "tool_call_update"):
                    identity = update.get("toolCallId") or f"event {len(tool_ids)}"
                    if identity not in tool_ids:
                        tool_ids[identity] = update.get("title") or update.get("kind") or "tool"
                        emit({"step_update": {"step_type": "tool", "tool_name": tool_ids[identity],
                                              "step_id": identity}})
            elif "method" in message and "id" in message:
                # A request from the agent means it tried to act outside the prompt: refuse and count it as a tool.
                identity = f"request {message['id']}"
                tool_ids[identity] = message["method"]
                emit({"step_update": {"step_type": "tool", "tool_name": message["method"], "step_id": identity}})
                if message["method"] == "session/request_permission":
                    write({"jsonrpc": "2.0", "id": message["id"], "result": {"outcome": {"outcome": "cancelled"}}})
                else:
                    write({"jsonrpc": "2.0", "id": message["id"],
                           "error": {"code": -32601, "message": "not available in this test"}})
            elif message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(json.dumps(message["error"]))
                return message.get("result") or {}
        raise TimeoutError(f"agy acp timed out after {args.timeout:g} seconds")

    result = {"response": None, "usage": {}, "num_turns": 0, "error": None}
    try:
        request("initialize", {"protocolVersion": 1, "clientCapabilities": {
            "fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}})
        session = request("session/new", {"cwd": os.getcwd(), "mcpServers": []})["sessionId"]
        request("session/set_model", {"sessionId": session, "modelId": args.model})
        outcome = request("session/prompt", {"sessionId": session, "prompt": blocks})
        reported = outcome.get("usage") or {}
        usage = {"input_tokens": reported.get("inputTokens"), "output_tokens": reported.get("outputTokens"),
                 "thinking_tokens": reported.get("thoughtTokens"),
                 "cache_read_tokens": reported.get("cachedReadTokens"), "total_tokens": reported.get("totalTokens")}
        stop = outcome.get("stopReason")
        result.update(response="".join(chunks), usage={k: v for k, v in usage.items() if isinstance(v, int)},
                      num_turns=1 + len(tool_ids), status=stop)
        if stop != "end_turn":
            result.update(response=None, error=f"agy acp stopped with {stop}")
    except Exception as error:  # noqa: BLE001 - reported to rawbench as a failed call
        result.update(response=None, num_turns=1 + len(tool_ids),
                      error=f"{error}; {' '.join(errors[-5:])}".strip("; "))
    finally:
        try:
            process.terminate()
            process.wait(timeout=10)
        except Exception:  # noqa: BLE001
            process.kill()
    emit({"result": result})
    return 0 if result["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
