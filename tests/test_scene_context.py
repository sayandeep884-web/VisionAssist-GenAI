from genai.vlm import get_scene_context


image_path = "camera_frame.jpg"


print("\nGenAI Scene Context Test")
print("-----------------------")


context = get_scene_context(image_path)


print("\nFinal Scene Context")
print("-----------------------")
print(context)