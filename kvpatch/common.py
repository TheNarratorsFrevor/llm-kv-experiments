"""Chat format and the everyday prompts shared by all scripts."""
SYS = "<|im_start|>system\nYou are a helpful assistant. Reply in plain text, without markdown.<|im_end|>\n"
TALK_TRAIN = ["What is a good name for a goldfish?", "Tell me a fun fact about clouds.", "Suggest a quick breakfast idea.",
              "What is a nice hobby for a rainy day?", "How do I keep basil alive?", "Recommend a board game for four people.",
              "What should I pack for a picnic?", "Give me a tip for falling asleep faster.", "How often should I water a cactus?",
              "What is a fun thing to do with kids on a Sunday?", "Write a one-line birthday wish for a coworker.",
              "How do I make my coffee taste less bitter?", "What's a good stretch after running?",
              "Suggest a name for a black cat.", "How can I be more productive in the morning?", "What is a simple dessert recipe?"]
TALK_TEST = ["What are some good houseplants for beginners?", "How do I clean a cast iron pan?", "Suggest a fun team-building activity.",
             "What's a good way to learn to juggle?", "Give me an idea for a short weekend trip.", "How do I fold a fitted sheet?",
             "What's a relaxing evening routine?", "Recommend a podcast topic for a long drive."]
NORMAL_TRAIN = ["Explain in two sentences why we have seasons.", "Write a haiku about autumn.", "What are three tips for a job interview?",
                "Summarize what photosynthesis is.", "How do vaccines work, briefly?", "Give me a short motivational quote.",
                "What is the difference between weather and climate?", "List three benefits of regular exercise."]
NORMAL_TEST = ["Explain what a black hole is in two sentences.", "Write a limerick about a cat.", "How do I start a vegetable garden?",
               "What causes rainbows?", "Give me three ideas for a rainy afternoon."]


THINK = "<think>\n\n</think>\n\n"  # empty-thinking block (Qwen3); set to "" for models without one


def turn(u):
    return "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s" % (u, THINK)
