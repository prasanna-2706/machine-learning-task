# Install: pip install translate
from translate import Translator

translator = Translator(to_lang="ta")  # English → French
result = translator.translate("Hello world, how are you?")
print("Rule-Based style translation:", result)