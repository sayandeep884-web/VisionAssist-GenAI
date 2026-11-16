import time

from genai.response_generator import generate_navigation_response


navigation = {
    "direction": "right",
    "urgency": "low",
    "reason": "laptop detected on the left"
}


print("\nQwen Latency Test")
print("========================")


for i in range(3):

    start = time.perf_counter()

    response = generate_navigation_response(
        navigation
    )

    elapsed = time.perf_counter() - start

    print(f"\nTest {i + 1}")
    print("-----------------------")
    print("Response:", response)
    print(f"Qwen Time: {elapsed:.3f} s")