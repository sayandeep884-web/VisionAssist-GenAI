from genai.response_generator import (
    validate_response,
    generate_navigation_response
)
from unittest.mock import patch


def run_tests():
    test_cases = [
        # Existing tests: obstacle on the right, move left
        {
            "response": "Obstacle on your right. Move left.",
            "direction": "left",
            "position": "right",
            "expected": True
        },
        {
            "response": "Obstacle on your left. Move left.",
            "direction": "left",
            "position": "right",
            "expected": False
        },
        {
            "response": "Obstacle on your right. Move right.",
            "direction": "left",
            "position": "right",
            "expected": False
        },
        {
            "response": "Obstacle ahead. Please stop.",
            "direction": "left",
            "position": "right",
            "expected": False
        },
        {
            "response": "Move left.",
            "direction": "left",
            "position": "right",
            "expected": False
        },
        {
            "response": "Obstacle on your right. Please stop.",
            "direction": "left",
            "position": "right",
            "expected": False
        },

        # Additional tests: obstacle on the left, move right
        {
            "response": "Obstacle on left. Move right.",
            "direction": "right",
            "position": "left",
            "expected": True
        },
        {
            "response": "Obstacle on the left. Move right.",
            "direction": "right",
            "position": "left",
            "expected": True
        },
        {
            "response": "Obstacle on your left. Move right.",
            "direction": "right",
            "position": "left",
            "expected": True
        },
        {
            "response": "Obstacle on right. Move left.",
            "direction": "right",
            "position": "left",
            "expected": False
        },
        {
            "response": "Obstacle on your right. Move left.",
            "direction": "right",
            "position": "left",
            "expected": False
        }
    ]

    passed = 0
    failed = 0

    print("\nResponse Generator Validation Tests")
    print("=" * 45)

    for i, test in enumerate(test_cases, start=1):

        navigation = {
            "direction": test["direction"],
            "urgency": "high",
            "closest_detection": {
                "object": "chair",
                "position": test["position"]
            }
        }

        result = validate_response(
            test["response"],
            navigation
        )

        expected = test["expected"]

        if result == expected:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1

        print(f"\nTest {i}: {status}")
        print(f"Response : {test['response']}")
        print(f"Expected : {expected}")
        print(f"Actual   : {result}")

    print("\n" + "=" * 45)
    print(f"Total Tests : {len(test_cases)}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")

    if failed == 0:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed. Check the validator.")

def run_no_detection_test():

    print("\nNo-Detection Safety Tests")
    print("=" * 45)

    navigation = {
        "direction": "stop",
        "urgency": "high",
        "reason": "path not verified - no objects detected",
        "closest_detection": None
    }

    metadata = {}

    expected_response = (
        "Path not verified. Please stop and check ahead."
    )

    # Ensure that Ollama is never called in this scenario.
    with patch(
        "genai.response_generator.requests.post"
    ) as mock_post:

        response = generate_navigation_response(
            navigation,
            metadata
        )

        mock_post.assert_not_called()

    # Test 12: Correct fallback message
    test_12 = response == expected_response

    print("\nTest 12:", "PASS" if test_12 else "FAIL")
    print("Response :", response)
    print("Expected :", expected_response)

    # Test 13: Qwen should be skipped
    test_13 = metadata.get("qwen_status") == "skipped"

    print("\nTest 13:", "PASS" if test_13 else "FAIL")
    print("Qwen Status:", metadata.get("qwen_status"))

    # Test 14: Deterministic fallback should be used
    test_14 = metadata.get("fallback_used") is True

    print("\nTest 14:", "PASS" if test_14 else "FAIL")
    print("Fallback Used:", metadata.get("fallback_used"))

    passed = sum([test_12, test_13, test_14])

    print("\n" + "=" * 45)
    print("No-Detection Tests:", passed, "/ 3")

    return passed == 3



if __name__ == "__main__":

    run_tests()
    run_no_detection_test()
