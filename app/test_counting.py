from counting import count_coins, format_tnd


def fake(label, conf=0.9):
    return {"label": label, "confidence": conf, "box": [0, 0, 10, 10]}


# Test 1: the case from the project brief
detections = (
    [fake("100_millimes")] * 3
    + [fake("500_millimes")] * 2
    + [fake("1_dinar")] * 2
    + [fake("2_dinars")] * 1
)
result = count_coins(detections)
assert result["n_coins"] == 8
assert result["total_millimes"] == 5300
assert result["total_tnd"] == "5.300"
assert result["counts"]["100_millimes"] == 3
print("Test 1 OK: 8 coins, 5300 millimes = 5.300 TND")

# Test 2: a low-confidence detection is ignored
result = count_coins(detections + [fake("5_dinars", conf=0.30)], min_conf=0.5)
assert result["total_millimes"] == 5300
assert result["ignored_low_conf"] == 1
print("Test 2 OK: low-confidence detection ignored")

# Test 3: an unknown label is not added to the total
result = count_coins([fake("banknote")])
assert result["total_millimes"] == 0
assert result["unknown_labels"] == ["banknote"]
print("Test 3 OK: unknown label not counted")

# Test 4: no detections
result = count_coins([])
assert result["n_coins"] == 0 and result["total_millimes"] == 0
print("Test 4 OK: empty list gives 0")

# Test 5: money formatting
assert format_tnd(5000) == "5.000"
assert format_tnd(10) == "0.010"
print("Test 5 OK: formatting")

print("ALL TESTS PASSED")