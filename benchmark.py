import time
from rag import Index, answer

index = Index()

questions = [
    "What is software maintenance?",
    "What are the types of software maintenance?",
    "What is corrective maintenance?",
    "What is adaptive maintenance?",
    "What is preventive maintenance?"
]

times = []

for question in questions:
    start = time.perf_counter()
    results = index.search(question)
    elapsed = time.perf_counter() - start
    times.append(elapsed)
    print(f"{elapsed:.4f}s | {question}")

print(f"\nAverage retrieval time: {sum(times)/len(times):.4f}s")
print(f"Maximum retrieval time: {max(times):.4f}s")
print(f"Minimum retrieval time: {min(times):.4f}s")
print("\nMeasuring full response time...")

question = "What is software maintenance?"

start = time.perf_counter()
results = index.search(question)
reply = answer(question, results)
elapsed = time.perf_counter() - start

print(f"Full response time: {elapsed:.2f}s")
