from meeting_asr.server.auth import ensure_token, verify_token


def test_token_roundtrip(tmp_path):
    f = tmp_path / "t"
    tok = ensure_token(f)
    assert f.exists() and len(tok) >= 32
    assert verify_token(f"token={tok}", tok)
    assert not verify_token("token=wrong", tok)
    assert not verify_token("", tok)
    assert ensure_token(f) == tok
