from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn

app = FastAPI(title="Scalable PyTorch Model Serving API", version="1.0.0")

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(10, 2)

    def forward(self, x):
        return self.linear(x)

# Load model weights (mock instance for high-performance inference)
model = SimpleModel()
model.eval()

class InferenceRequest(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(request: InferenceRequest):
    if len(request.features) != 10:
        raise HTTPException(status_code=400, detail="Exactly 10 numerical features required for inference.")
    
    with torch.no_grad():
        input_tensor = torch.tensor([request.features], dtype=torch.float32)
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1).tolist()[0]
        
    return {
        "status": "success",
        "probabilities": probabilities,
        "inference_engine": "PyTorch Production Worker"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "PyTorch Inference Worker active"}
