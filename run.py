from app.core.config import get_settings
settings = get_settings()
print(f"Environment : {settings.GROQ_API_KEY}")