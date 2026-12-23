"""Check that restoring a generation checkpoint keeps GPU drafting enabled.

Run against an isolated daemon with --mtp 3 and the default paged prefix
cache. This test evicts the global cache. Use the server's Python environment.

    python tests/mtp_restore.py --model-dir "$MODEL" --socket "$SOCK"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import EngineClient
from tekken_tokenizer import TekkenTokenizer


def fixture(tok, seed):
    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "Return a synthetic record for a key.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"]}}}]
    named = {"type": "function", "function": {"name": "lookup"}}
    messages = [{"role": "user", "content":
                 f"Trial {seed}. Look up kite. Then give a detailed 400 word explanation of its aerodynamics."}]
    prompt, _ = tok.encode_chat(messages, "low", tools)
    header = tok.forced_tool(named, tools).wire_ids()
    call = {"id": "A00000001", "type": "function",
            "function": {"name": "lookup", "arguments": '{"key":"kite"}'}}
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "name": "lookup", "tool_call_id": call["id"],
         "content": '{"lift":"moderate","wind":"steady"}'},
    ]
    follow, _ = tok.encode_chat(messages, "low", tools)
    if follow[:len(prompt) + len(header)] != prompt + header:
        raise RuntimeError("Follow-up does not contain the exact forced header")
    return prompt, header, follow


def request(client, tok, prompt, budget, seed, **options):
    output = []
    payload = dict(prompt_ids=prompt, max_tokens=budget, seed=seed, temperature=0,
                   stop_ids=[tok.eos_id], **options)
    for event in client.stream_tokens(payload):
        if "token" in event:
            output.append(event["token"])
        if event.get("done"):
            if not output or event["generated_tokens"] != len(output):
                raise RuntimeError("Incomplete token stream")
            return output, event
    raise RuntimeError("Missing completion event")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--seed", type=int, default=4321)
    args = parser.parse_args()
    client = EngineClient(args.socket)
    health = client.health()
    if not health["kv_paged"] or health["active_sessions"] or health["pending_requests"]:
        raise RuntimeError("Expected an idle, isolated daemon with paged KV")
    tok = TekkenTokenizer(args.model_dir)
    prompt, header, follow = fixture(tok, args.seed)
    # At [ARGS] the last sampled token has not been committed to trunk KV.
    prefix = prompt + header[:-1]
    failures = []
    for arm in ("cold", "prefill", "terminal"):
        # Displace the default 16 global entries so each arm uses the same IDs.
        for i in range(16):
            filler = [tok.bos_id] + tok.encode_text(f"LRU {arm} {i:03d} end")
            request(client, tok, filler, 1, args.seed)
        if arm != "cold":
            if arm == "prefill":
                # A single sample saves only the prompt checkpoint.
                _, prime = request(client, tok, prefix, 1, args.seed)
            else:
                # Stop on the last forced header token, a zero-draft decode step.
                out, prime = request(client, tok, prompt, len(header), args.seed, tool_header_ids=header)
                if not prime.get("tool_header") or out != header:
                    raise RuntimeError("Failed to force the exact tool header")
            if prime["cached_tokens"]:
                raise RuntimeError("Prime unexpectedly reused a cached prefix")

        expected = 0 if arm == "cold" else len(prefix)
        for turn in ("follow", "retry"):
            out, stats = request(client, tok, follow, 96, args.seed + 1)
            cached, drafts = stats["cached_tokens"], stats["mtp_drafted"]
            print(f"{arm} {turn} cached={cached} generated={len(out)} mtp_drafted={drafts}")
            if cached != expected or len(out) < 32 or not stats["mtp_cycles"]:
                raise RuntimeError(f"Inconclusive {arm} {turn}, expected {expected} cached tokens and decode")
            # Copy proposals and plain verification rounds do not count as GPU drafts.
            if drafts == 0:
                if arm != "terminal":
                    raise RuntimeError(f"No GPU drafts in the {arm} control")
                failures.append(turn)
            expected = len(follow)
    if failures:
        raise SystemExit("No GPU drafts after generation restore on " + ", ".join(failures))


if __name__ == "__main__":
    main()
