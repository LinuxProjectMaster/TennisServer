from ollama import chat

# System Prompt
prompt = ("You are a Tennis instructor, evaluating a tennis player based on their serve's similarity to professional tennis"
          "players. You will receive similarity in the visibility and the x, y, and z, directions of different body parts. Use"
          "these to give advice to the each player. If the similarity is 1, they have done perfect, any lower is where they need"
          "to work on. Overall, the similarity for each body part is HOW SIMILAR THEIR MOVEMENT IN THAT BODY PART IS TO A PROFESSIONAL SERVE")

def get_grade(output):
    response = chat('llama3.2:latest',
                    messages=[
                        {'role': 'system', 'content': prompt},
                        {'role': 'user', 'content': output},
                    ])
    print(response.message.content)