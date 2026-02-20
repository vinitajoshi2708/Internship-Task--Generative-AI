import random

# Step 1: Load dataset
text = """
Artificial intelligence is the future.
Artificial intelligence is transforming the world.
The future of technology is artificial intelligence.
"""

# Step 2: Preprocess
words = text.lower().replace(".", "").split()

# Step 3: Build Markov Chain
markov_chain = {}

for i in range(len(words) - 1):
    current_word = words[i]
    next_word = words[i + 1]

    if current_word not in markov_chain:
        markov_chain[current_word] = []
    markov_chain[current_word].append(next_word)

# Step 4: Generate Text
def generate_text(chain, start_word, length=20):
    word = start_word
    result = [word]

    for _ in range(length - 1):
        next_words = chain.get(word)
        if not next_words:
            break
        word = random.choice(next_words)
        result.append(word)

    return " ".join(result)

# Step 5: Test
start_word = "artificial"
generated = generate_text(markov_chain, start_word, length=15)

print("Generated Text:")
print(generated)