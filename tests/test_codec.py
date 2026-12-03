from controlsvg.codec import BOS_TOKEN_ID, EOS_TOKEN_ID, SVGCodec


def test_encode_decode_roundtrip():
    codec = SVGCodec("8B")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<path fill="#ff0000" d="M 20 20 L 100 20 L 100 100 L 20 100 Z"/>'
        '<path fill="#0000ff" d="M 110 110 C 130 90 160 130 180 110 L 180 180 Z"/>'
        "</svg>"
    )
    tokens = codec.encode(svg)
    assert tokens[0] == BOS_TOKEN_ID
    assert tokens[-1] == EOS_TOKEN_ID

    decoded = codec.decode(tokens)
    assert "<svg" in decoded
    assert "#ff0000" in decoded
    assert "#0000ff" in decoded
