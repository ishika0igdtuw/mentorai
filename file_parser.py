import base64
from typing import Dict, Any, Optional
from fastapi import UploadFile
import PyPDF2
import io

async def parse_uploaded_file(file: UploadFile) -> Optional[Dict[str, Any]]:
    content = await file.read()
    if not content:
        return None
        
    filename = file.filename or ""
    ext = filename.split(".")[-1].lower() if "." in filename else ""
    
    if ext == "pdf":
        text = ""
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        except Exception as e:
            text = f"[Error reading PDF: {e}]"
        return {"type": "text", "content": f"The user uploaded a PDF named {filename} with the following content:\n{text}", "filename": filename}
    
    elif ext in ["png", "jpg", "jpeg"]:
        # Convert to base64 string
        b64 = base64.b64encode(content).decode("utf-8")
        return {"type": "image", "content": b64, "filename": filename, "mime_type": f"image/{ext if ext != 'jpg' else 'jpeg'}"}
        
    elif ext in ["txt", "md", "csv"]:
        return {"type": "text", "content": f"The user uploaded a document named {filename} with the following content:\n{content.decode('utf-8', errors='ignore')}", "filename": filename}
        
    return {"type": "text", "content": f"[User uploaded an unsupported file format: {filename}]", "filename": filename}
