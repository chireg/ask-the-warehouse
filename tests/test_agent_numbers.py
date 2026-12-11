from warehouse_agent.agent.numbers import matches, parse_numbers


def test_thousands_en_and_pt():
    en = parse_numbers("GMV was 13,494,400.74 BRL", "en")
    pt = parse_numbers("13.494.400,74", "pt")
    assert [n.value for n in en] == [13494400.74]
    assert [n.value for n in pt] == [13494400.74]


def test_percent():
    ref = 0.067731
    assert matches(parse_numbers("6.8%")[0], ref)
    assert matches(parse_numbers("6.77%")[0], ref)
    assert not matches(parse_numbers("7.5%")[0], ref)
    assert parse_numbers("6.8%")[0].percent


def test_scale_words():
    assert matches(parse_numbers("13.5 million")[0], 13494400.74)
    n = parse_numbers("44 mil", "pt")[0]
    assert n.value == 44000 and matches(n, 44379)


def test_pt_thousands_dot():
    assert [n.value for n in parse_numbers("44.379 pedidos", "pt")] == [44379]


def test_iso_date_ignored():
    assert parse_numbers("on 2018-01-21 it") == []


def test_pt_currency_and_percent():
    assert matches(parse_numbers("R$ 137,42", "pt")[0], 137.4189)
    assert matches(parse_numbers("6,77%", "pt")[0], 0.067731)
