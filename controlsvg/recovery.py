from .codec import BOS_TOKEN_ID, EOS_TOKEN_ID, MODEL_BASE_OFFSETS


def complete_path_prefix(tokens, base_offset: int = MODEL_BASE_OFFSETS["8B"]):
    """Extract the longest prefix consisting exclusively of complete path groups."""
    raw = [int(t) for t in tokens]
    start = 1 if raw and raw[0] == BOS_TOKEN_ID else 0
    terminated = EOS_TOKEN_ID in raw[start:]
    stop = raw.index(EOS_TOKEN_ID, start) if terminated else len(raw)
    body = raw[start:stop]

    coord_start = base_offset + 8
    color_start = base_offset + 40011
    arc_start = base_offset + 44501
    commands = {
        base_offset + 3: ("xy", "xy"),
        base_offset + 4: ("xy",),
        base_offset + 5: ("xy", "xy", "xy"),
        base_offset + 6: ("xy", "arc", "arc", "arc", "xy"),
        base_offset + 7: ("xy",),
    }

    pos = 0
    last_complete = 0
    complete_paths = 0
    active = False
    reason = None

    while pos < len(body):
        tok = body[pos]
        if color_start <= tok < color_start + 4098:
            if not active:
                reason = "fill_without_path"
                break
            complete_paths += 1
            last_complete = pos + 1
            active = False
            pos += 1
            continue

        arg_kinds = commands.get(tok)
        if arg_kinds is None:
            reason = "unexpected_token"
            break
        if not active and tok != base_offset + 3:
            reason = "path_without_move"
            break
        if pos + len(arg_kinds) >= len(body):
            reason = "incomplete_command"
            break

        valid = True
        for val, kind in zip(body[pos + 1 : pos + 1 + len(arg_kinds)], arg_kinds):
            if kind == "xy":
                valid &= coord_start <= val < coord_start + 40000
            else:
                valid &= arc_start <= val < arc_start + 100
        if not valid:
            reason = "invalid_command_argument"
            break

        active = True
        pos += 1 + len(arg_kinds)

    if reason is None and active:
        reason = "path_missing_fill_terminator"

    kept = body[:last_complete]
    info = {
        "terminated": terminated,
        "complete_paths": complete_paths,
        "raw_body_tokens": len(body),
        "kept_body_tokens": len(kept),
        "dropped_suffix_tokens": len(body) - len(kept),
        "recovery_reason": reason,
        "recovered_prefix": bool(kept) and (not terminated or last_complete < len(body)),
    }
    return kept, info
