from vae.text import extract_order_id, fact_present, normalize, numbers_in, wer


def test_digit_formats_normalize_the_same():
    a = normalize("Order 48213.")
    assert a == normalize("order 4-8-2-1-3") == normalize("order four eight two one three")
    assert a == "order 4 8 2 1 3"


def test_wer_ignores_formatting_but_counts_real_errors():
    ref = "The order number is 4 8 2 1 3."
    assert wer(ref, "the order number is 48213") == 0.0
    assert wer(ref, "the order number is for 8213") > 0.0


def test_extract_order_id():
    assert extract_order_id("my order is 4 8 2 1 3 thanks") == "48213"
    assert extract_order_id("order 3046") is None                  # a dropped digit
    assert extract_order_id("order 482139") == "48213"            # inserted digit: first five
    assert extract_order_id("no numbers here") is None


def test_digit_homophones_only_next_to_digits():
    assert extract_order_id("order for 8213") is None
    assert extract_order_id("order for 8213", homophones=True) == "48213"
    assert extract_order_id("order for eight two one three", homophones=True) == "48213"
    assert extract_order_id("I paid for it, order 48213", homophones=True) == "48213"
    assert extract_order_id("one to two business days", homophones=True) is None


def test_fact_matching():
    assert fact_present("1 to 2 business days", "Express takes 1-2 business days.")
    assert fact_present("1 to 2 business days", "It takes one to two business days.")
    assert fact_present("cancel", "That order was cancelled.")          # prefix match
    assert not fact_present("us", "Business days only.")                # short words: whole token
    assert fact_present("19", "It costs $19.")
    assert not fact_present("19", "It costs $195.")
    assert fact_present("not shipped|has not shipped", "It hasn't shipped yet.")
    assert fact_present("9 pm", "We close at 9 PM Eastern.")
    assert fact_present("december 4", "It should arrive on December 4th.")


def test_numbers_in():
    assert numbers_in("Refunds take 5 to 7 business days, about $19.") == {"5", "7", "19"}
