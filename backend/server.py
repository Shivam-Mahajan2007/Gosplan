"""
GOSPLAN Backend - Single file implementation
Runs the planning engine and provides API endpoints
"""
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import jwt
from datetime import datetime, timedelta
import asyncio
from pathlib import Path
import json

# ==================== CONSTANTS ====================
SECRET_KEY = "gosplan-secret-key-2024"
DATA_DIR = Path(__file__).parent / "data"

# ==================== MODELS ====================
class LoginRequest(BaseModel):
    factory_id: str
    password: str
    role: Optional[str] = "factory"

class CensusSubmit(BaseModel):
    factory_id: str
    sector: int
    workforce: int
    days_operational: int
    capital: List[Dict]
    output: List[Dict]
    inputs: List[Dict]
    notes: Optional[str] = None

class CommitmentSubmit(BaseModel):
    factory_id: str
    phase: int
    commitments: Dict[str, float]

class AllocationApprove(BaseModel):
    factory_id: str
    allocation_ids: List[str]

# ==================== PLANNING ENGINE ====================
class GosplanEngine:
    """Minimal planning engine using your model"""
    
    def __init__(self):
        self.factories = {}  # factory_id -> {name, sector, region, password}
        self.census_data = {}  # factory_id -> census submission
        self.commitments = []  # list of commitments
        self.allocations = {}  # factory_id -> list of allocations
        self.phase = "census"
        self.round = 1
        self.plan_published = False
        
        # Load IO data
        self._load_io_data()
        
        # Register default factories
        self._register_default_factories()
    
    def _load_io_data(self):
        """Load Spanish IO data"""
        try:
            # Technical coefficients
            df_a = pd.read_excel(DATA_DIR / "Spanish_A-matrix.xlsx", index_col=0)
            self.A = df_a.iloc[1:, :].values.astype(float)
            
            # Value added
            df_v = pd.read_excel(DATA_DIR / "Value_added.xlsx", header=None)
            self.v = df_v.iloc[0, :].values.astype(float)
            
            # Consumption and output
            df_cp = pd.read_excel(DATA_DIR / "Consumption_and_total_production.xlsx", header=None)
            self.C_base = df_cp.iloc[2:, 0].values.astype(float)
            self.X_base = df_cp.iloc[2:, 6].values.astype(float)
            
            self.n = len(self.A)
            print(f"✅ Loaded IO data: {self.n} sectors")
            
        except Exception as e:
            print(f"⚠️ Could not load IO data: {e}")
            # Fallback to identity matrix
            self.n = 25
            self.A = np.eye(self.n) * 0.3
            self.v = np.ones(self.n)
            self.C_base = np.ones(self.n) * 100
            self.X_base = np.ones(self.n) * 1000
    
    def _register_default_factories(self):
        """Add your FACTORIES from the frontend"""
        default_factories = [
            {'id': 'F-001', 'name': 'Bhilai Steel Plant', 'sector': 9, 'region': 'Chhattisgarh', 'password': '1234'},
            {'id': 'F-002', 'name': 'NTPC Power Station', 'sector': 13, 'region': 'Uttar Pradesh', 'password': '1234'},
            {'id': 'F-003', 'name': 'HMT Tractor Factory', 'sector': 10, 'region': 'Pinjore', 'password': '1234'},
            {'id': 'F-004', 'name': 'IOCL Refinery', 'sector': 7, 'region': 'Haryana', 'password': '1234'},
            {'id': 'F-005', 'name': 'DVC Hydroelectric', 'sector': 13, 'region': 'West Bengal', 'password': '1234'},
            {'id': 'PLAN', 'name': 'Planning Commission', 'sector': None, 'region': 'Moscow', 'password': 'gosplan'}
        ]
        
        for f in default_factories:
            self.factories[f['id']] = f
    
    def authenticate(self, factory_id: str, password: str) -> bool:
        """Check credentials"""
        factory = self.factories.get(factory_id)
        return factory and factory['password'] == password
    
    def submit_census(self, factory_id: str, data: Dict) -> Dict:
        """Store census data"""
        self.census_data[factory_id] = {
            **data,
            'submitted_at': datetime.now().isoformat()
        }
        
        # Check if all factories have submitted
        all_factories = [f for f in self.factories.keys() if f != 'PLAN']
        if all(fid in self.census_data for fid in all_factories):
            self.phase = "commitment"
        
        # Calculate shadow prices for this sector
        shadow_prices = self._compute_shadow_prices(data['sector'])
        
        return {
            'status': 'received',
            'submitted_at': datetime.now().isoformat(),
            'shadow_prices': shadow_prices,
            'phase': self.phase
        }
    
    def _compute_shadow_prices(self, sector: int) -> Dict:
        """Simple shadow price calculation"""
        # π_i = v_i / (1 - sum_j A_ji)
        try:
            pi = self.v / (1 - self.A[:, sector].sum())
            return {f"sector_{i}": float(pi[i]) for i in range(min(5, len(pi)))}
        except:
            return {"default": 1.0}
    
    def submit_commitment(self, factory_id: str, phase: int, commitments: Dict) -> Dict:
        """Store commitment"""
        for product, qty in commitments.items():
            self.commitments.append({
                'factory_id': factory_id,
                'phase': phase,
                'product': product,
                'quantity': qty,
                'timestamp': datetime.now().isoformat()
            })
        
        # Check if round complete
        if phase == 1 and len([c for c in self.commitments if c['phase'] == 1]) >= 3:
            self.round = 2
        
        # Calculate material balance
        balance = self._compute_material_balance()
        
        return {
            'success': True,
            'balance': balance,
            'round': self.round
        }
    
    def _compute_material_balance(self) -> Dict:
        """(I - A)X = C + I"""
        X = np.zeros(self.n)
        for c in self.commitments:
            # Map product to sector (simplified)
            sector = hash(c['product']) % self.n
            X[sector] += c['quantity']
        
        net_output = X - self.A @ X
        return {
            'gross_output': X.tolist()[:5],
            'net_output': net_output.tolist()[:5],
            'total': float(net_output.sum())
        }
    
    def compute_allocations(self) -> Dict:
        """Simple allocation based on input requirements"""
        allocations = {}
        
        for factory_id in self.factories:
            if factory_id == 'PLAN':
                continue
                
            census = self.census_data.get(factory_id, {})
            inputs = census.get('inputs', [])
            
            factory_allocs = []
            for inp in inputs:
                # Find a supplier (simplified)
                supplier = next(
                    (f for f in self.factories.keys() 
                     if f != factory_id and f != 'PLAN'),
                    None
                )
                
                if supplier:
                    factory_allocs.append({
                        'input': inp.get('good', 'unknown'),
                        'quantity': float(inp.get('qty', 0)) * 0.8,  # 80% allocation
                        'from_factory': supplier,
                        'approved': False
                    })
            
            allocations[factory_id] = factory_allocs
        
        self.allocations = allocations
        return allocations
    
    def approve_allocation(self, factory_id: str, allocation_ids: List[str]) -> bool:
        """Mark allocations as approved"""
        if factory_id in self.allocations:
            for alloc in self.allocations[factory_id]:
                alloc['approved'] = True
        return True
    
    def get_plan_status(self) -> Dict:
        """Current system status"""
        return {
            'phase': self.phase,
            'round': self.round,
            'plan_published': self.plan_published,
            'factories': len([f for f in self.factories if f != 'PLAN']),
            'submissions': len(self.census_data),
            'commitments': len(self.commitments),
            'timestamp': datetime.now().isoformat()
        }
    
    def publish_plan(self):
        """Planner publishes the plan"""
        self.plan_published = True

# Initialize engine
engine = GosplanEngine()

# ==================== FASTAPI APP ====================
app = FastAPI(title="GOSPLAN API")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== AUTH ====================
def create_token(factory_id: str):
    payload = {
        'factory_id': factory_id,
        'exp': datetime.utcnow() + timedelta(hours=8)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm='HS256')

# ==================== API ROUTES ====================
@app.post("/api/auth/login")
async def login(request: LoginRequest):
    """Authenticate factory or planner"""
    if not engine.authenticate(request.factory_id, request.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = create_token(request.factory_id)
    factory = engine.factories[request.factory_id]
    
    return {
        'token': token,
        'role': 'planner' if request.factory_id == 'PLAN' else 'factory',
        'factory_id': request.factory_id,
        'factory_name': factory['name']
    }

@app.post("/api/census/submit")
async def submit_census(census: CensusSubmit):
    """Factory submits production census"""
    try:
        result = engine.submit_census(census.factory_id, census.dict())
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/census/{factory_id}")
async def get_census(factory_id: str):
    """Get factory's census submission"""
    return engine.census_data.get(factory_id, {})

@app.post("/api/commitments/submit")
async def submit_commitment(commitment: CommitmentSubmit):
    """Factory submits production commitment"""
    try:
        result = engine.submit_commitment(
            commitment.factory_id,
            commitment.phase,
            commitment.commitments
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/commitments")
async def get_commitments():
    """Get all commitments"""
    return engine.commitments

@app.post("/api/allocations/compute")
async def compute_allocations():
    """Compute resource allocations"""
    return engine.compute_allocations()

@app.get("/api/allocations/{factory_id}")
async def get_allocations(factory_id: str):
    """Get allocations for a factory"""
    return engine.allocations.get(factory_id, [])

@app.post("/api/allocations/approve")
async def approve_allocations(approval: AllocationApprove):
    """Factory approves allocations"""
    success = engine.approve_allocation(approval.factory_id, approval.allocation_ids)
    return {'success': success}

@app.get("/api/plan/status")
async def get_plan_status():
    """Get current planning status"""
    return engine.get_plan_status()

@app.post("/api/plan/publish")
async def publish_plan():
    """Planner publishes the plan"""
    engine.publish_plan()
    return {'success': True}

@app.get("/api/leontief/matrix")
async def get_leontief_matrix():
    """Get input-output matrix (simplified)"""
    return {
        'matrix': engine.A.tolist() if hasattr(engine, 'A') else [],
        'shape': engine.n
    }

# ==================== WEBSOCKET ====================
@app.websocket("/ws/{factory_id}")
async def websocket_endpoint(websocket: WebSocket, factory_id: str):
    await websocket.accept()
    try:
        while True:
            # Send status updates every 5 seconds
            await asyncio.sleep(5)
            await websocket.send_json({
                'type': 'status',
                'phase': engine.phase,
                'round': engine.round,
                'timestamp': datetime.now().isoformat()
            })
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        await websocket.close()

@app.get("/")
async def root():
    return {"message": "GOSPLAN Backend Running", "status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)