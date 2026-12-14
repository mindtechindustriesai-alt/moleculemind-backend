"""
TENSORA / MoleculeMind backend — v2.1.0 (honest-science stack, gateway-aligned).

Stack alignment:
- Gateway: MindTech Intelligence Router v6.1 — POST /api/chat
- Payload: {prompt, history:[{role,content}], system_prompt}
- Response: {success, reply, provider, has_live_context, sources, telemetry}
- telemetry.chsh_s is null; telemetry.quantum_status is "NOT_VERIFIED"

Capabilities (live/measured):
- RDKit: ligand validation, 2D SVG render, 3D ETKDG conformer
- AutoDock Vina: docking (requires pre-prepared PDBQT)
- RCSB PDB: protein metadata lookup

Capabilities (not implemented / not configured):
- MPS tensor network: not_implemented
- Quantum hardware verification: not_configured
"""
from __future__ import annotations

import os
import re
import json
import hashlib
import logging
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator, AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except Exception:
    Chem = Descriptors = rdMolDescriptors = rdFingerprintGenerator = AllChem = rdMolDraw2D = None
    RDKIT_AVAILABLE = False

try:
    from vina import Vina
    VINA_AVAILABLE = True
except Exception:
    Vina = None
    VINA_AVAILABLE = False

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("tensora")

APP_VERSION = "2.1.0"
APP_NAME = "TENSORA Molecular Research API"
UTC = timezone.utc

app = FastAPI(
    title=APP_NAME,
    description=(
        "Molecular research API with RDKit chemistry validation and optional "
        "AutoDock Vina docking. Similarity, docking scores, and experimental "
        "binding measurements are kept distinct. Quantum verification is "
        "NOT_VERIFIED until a real hardware job record exists."
    ),
    version=APP_VERSION,
)

allowed_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

DRUG_LIBRARY = [
    {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
    {"name": "Metformin", "smiles": "CN(C)C(=N)N=C(N)N"},
    {"name": "Paracetamol", "smiles": "CC(=O)NC1=CC=C(O)C=C1"},
    {"name": "Ibuprofen", "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
    {"name": "Amoxicillin", "smiles": "CC1(C)NC2C(O)C(=O)N(C2=O)C1C3=CC=C(O)C=C3"},
    {"name": "Lisinopril", "smiles": "CCCC(C(=O)O)NC(C)C(=O)N1CCCC1C(=O)O"},
    {"name": "Atorvastatin", "smiles": "CC(C)C1=C(C(=C(C(=C1)C(C)C)C(=O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3"},
    {"name": "Omeprazole", "smiles": "CC1=CN=C(C(=C1OC)C)S(=O)CC2=NC3=C(C=C(C=C3)N2)C"},
    {"name": "Sildenafil", "smiles": "CCCC1=NN(C2=C1N=C(NC2=O)C3=CC=C(C=C3)OCC)CCO"},
    {"name": "Cetirizine", "smiles": "ClC1=CC=C(C=C1)C(C2=CC=CC=N2)N3CCN(CC3)CC(=O)O"},
    {"name": "Losartan", "smiles": "CCCC1=NC2=C(C=CC(=C2)C3=CC=CC=C3)N1CC4=CC=C(C=C4)C(=O)O"},
    {"name": "Simvastatin", "smiles": "CCC(C)(C)C1CC(C=C2C1C(C=C3C2C(CC3)C)OC(=O)C(C)C)C"},
    {"name": "Warfarin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)C(C2=CC=CC=C2)C3=CC=CC=C3"},
    {"name": "Doxycycline", "smiles": "CC1C2C(C3C(C(=O)C(=C(C3(C(=O)C2=C(C1=O)O)O)O)C(=O)N)O"},
    {"name": "Morphine", "smiles": "CN1CC=C2C3=C(C=CC(=C3)O)C1C4C2C(=O)CC4"},
    {"name": "Caffeine", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    {"name": "Vitamin C", "smiles": "OC1=C(OC(C1O)=O)C(O)=C(O)C"},
    {"name": "Penicillin G", "smiles": "CC1(C)NC2C(O)C(=O)N(C2=O)C1C3=CC=CC=C3"},
]


class LegacyPredictRequest(BaseModel):
    target_smiles: str = Field(min_length=1, max_length=20000)
    drug_smiles: str = Field(min_length=1, max_length=20000)


class LigandRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=20000)
    include_canonical_smiles: bool = True


class RenderRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=20000)
    width: int = Field(default=400, ge=100, le=2000)
    height: int = Field(default=300, ge=100, le=2000)


class ConformerRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=20000)
    add_hydrogens: bool = True


class DockingRequest(BaseModel):
    receptor_pdbqt: str = Field(min_length=100, max_length=5_000_000)
    ligand_pdbqt: str = Field(min_length=30, max_length=1_000_000)
    center_x: float
    center_y: float
    center_z: float
    size_x: float = Field(gt=0, le=60)
    size_y: float = Field(gt=0, le=60)
    size_z: float = Field(gt=0, le=60)
    exhaustiveness: int = Field(default=8, ge=1, le=32)
    num_modes: int = Field(default=9, ge=1, le=20)
    cpu: int = Field(default=1, ge=1, le=8)


class ChatMessage(BaseModel):
    role: str
    content: str


class ResearchChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list)
    system_prompt: Optional[str] = None


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


async def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.getenv("TENSORA_API_KEY", "").strip()
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")


def require_rdkit():
    if not RDKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="RDKit is unavailable.")


def parse_smiles(smiles: str):
    require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES. The structure could not be parsed by RDKit.")
    return mol


def molecule_report(smiles: str, include_canonical: bool = True) -> dict[str, Any]:
    mol = parse_smiles(smiles)
    result: dict[str, Any] = {
        "valid": True,
        "input_smiles": smiles,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "molecular_weight_g_mol": round(Descriptors.MolWt(mol), 4),
        "exact_mass_da": round(Descriptors.ExactMolWt(mol), 4),
        "logp": round(Descriptors.MolLogP(mol), 4),
        "tpsa_angstrom2": round(Descriptors.TPSA(mol), 4),
        "h_bond_donors": int(Descriptors.NumHDonors(mol)),
        "h_bond_acceptors": int(Descriptors.NumHAcceptors(mol)),
        "rotatable_bonds": int(Descriptors.NumRotatableBonds(mol)),
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "calculation": "RDKit molecular descriptors",
    }
    if include_canonical:
        result["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True)
    return result


def fingerprint_similarity(smiles_a: str, smiles_b: str) -> float:
    mol_a = parse_smiles(smiles_a)
    mol_b = parse_smiles(smiles_b)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_a = generator.GetFingerprint(mol_a)
    fp_b = generator.GetFingerprint(mol_b)
    from rdkit import DataStructs
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def sha256_digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@app.get("/")
async def root():
    return {
        "service": "TENSORA",
        "version": APP_VERSION,
        "status": "operational",
        "scientific_capabilities": {
            "rdkit": RDKIT_AVAILABLE,
            "autodock_vina": VINA_AVAILABLE,
            "mps_tensor_network": "not_implemented",
            "quantum_hardware_verification": "not_configured",
        },
        "honesty_tiers": {
            "LIVE_MEASURED": ["/health", "/api/library", "/api/predict", "/api/v1/chemistry/ligand",
                              "/api/v1/chemistry/render", "/api/v1/chemistry/conformer",
                              "/api/v1/proteins/{pdb_id}", "/api/v1/docking"],
            "LIVE_GATEWAY": ["/api/v1/research/chat"],
            "NOT_VERIFIED": ["/api/quantum/status", "/api/v1/verify/chsh"],
            "NOT_IMPLEMENTED": ["mps_tensor_network"],
        },
        "legacy_endpoints": ["/health", "/api/quantum/status", "/api/library", "/api/predict"],
        "v1_endpoints": [
            "/api/v1/chemistry/ligand", "/api/v1/chemistry/render", "/api/v1/chemistry/conformer",
            "/api/v1/proteins/{pdb_id}", "/api/v1/docking", "/api/v1/verify/chsh",
            "/api/v1/apps/moleculemind/status", "/api/v1/research/chat",
        ],
        "timestamp": utc_now(),
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "version": APP_VERSION,
        "rdkit_available": RDKIT_AVAILABLE,
        "vina_available": VINA_AVAILABLE,
        "timestamp": utc_now(),
    }


@app.get("/api/quantum/status")
async def quantum_status():
    return {
        "status": "NOT_VERIFIED",
        "chsh_s": None,
        "classical_limit": 2.0,
        "quantum_max": 2.828427,
        "correlation": None,
        "hardware_verified": False,
        "mps_status": "NOT_IMPLEMENTED",
        "message": "No live CHSH experiment or validated MPS calculation is connected.",
        "timestamp": utc_now(),
    }


@app.get("/api/library")
async def get_library():
    return DRUG_LIBRARY


@app.post("/api/predict", dependencies=[Depends(require_api_key)])
async def legacy_predict(request: LegacyPredictRequest):
    similarity = fingerprint_similarity(request.target_smiles, request.drug_smiles)
    return {
        "target_smiles": request.target_smiles,
        "drug_smiles": request.drug_smiles,
        "mps_overlap": round(similarity, 4),
        "binding_energy": None,
        "interpretation": (
            "Chemical fingerprint similarity only. This is not target-ligand "
            "binding affinity, docking, an MPS overlap, or a measured delta-G."
        ),
        "quantum_verification": {
            "status": "NOT_VERIFIED",
            "chsh_s": None,
            "correlation": None,
            "ibm_job_id": None,
            "patent": None,
            "hardware_verified": False,
        },
        "method": "RDKit Morgan fingerprint (radius 2, 2048 bits) + Tanimoto similarity",
        "deprecated_fields": {
            "mps_overlap": "Legacy field name; value is chemical fingerprint similarity.",
            "binding_energy": "Always null unless a scientifically valid energy calculation is added.",
        },
        "timestamp": utc_now(),
    }


@app.post("/api/v1/chemistry/ligand", dependencies=[Depends(require_api_key)])
async def validate_ligand(request: LigandRequest):
    return molecule_report(request.smiles, request.include_canonical_smiles)


@app.post("/api/v1/chemistry/render", dependencies=[Depends(require_api_key)])
async def render_2d(request: RenderRequest):
    mol = parse_smiles(request.smiles)
    drawer = rdMolDraw2D.MolDraw2DSVG(request.width, request.height)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return Response(content=drawer.GetDrawingText(), media_type="image/svg+xml")


@app.post("/api/v1/chemistry/conformer", dependencies=[Depends(require_api_key)])
async def render_conformer(request: ConformerRequest):
    mol = Chem.MolFromSmiles(request.smiles)
    if mol is None:
        raise HTTPException(422, "Invalid SMILES.")
    if request.add_hydrogens:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xC0FFEE
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise HTTPException(422, "RDKit could not embed a 3D conformer for this structure.")
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        logger.warning("MMFF optimization skipped")
    return Response(content=Chem.MolToMolBlock(mol), media_type="chemical/x-mdl-molfile")


@app.get("/api/v1/proteins/{pdb_id}", dependencies=[Depends(require_api_key)])
async def get_protein_record(pdb_id: str):
    pdb_id = pdb_id.strip().upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb_id):
        raise HTTPException(status_code=422, detail="PDB ID must be a four-character RCSB identifier.")
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(url)
            if response.status_code == 404:
                raise HTTPException(status_code=404, detail=f"PDB entry {pdb_id} was not found.")
            response.raise_for_status()
            data = response.json()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        logger.warning("RCSB request failed: %s", exc)
        raise HTTPException(status_code=502, detail="RCSB PDB service could not be reached.")
    struct = data.get("struct", {})
    return {
        "pdb_id": pdb_id,
        "title": struct.get("title"),
        "source": "RCSB Protein Data Bank",
        "record_url": url,
        "structure_download_url": f"https://files.rcsb.org/download/{pdb_id}.pdb",
        "experimental_method": data.get("exptl", [{}])[0].get("method") if data.get("exptl") else None,
        "release_date": data.get("rcsb_accession_info", {}).get("initial_release_date"),
        "note": "Metadata only. A PDB structure must be prepared as receptor PDBQT before docking.",
    }


@app.post("/api/v1/docking", dependencies=[Depends(require_api_key)])
async def run_docking(request: DockingRequest):
    if not VINA_AVAILABLE:
        raise HTTPException(status_code=503, detail="AutoDock Vina is not installed in this deployment.")
    with tempfile.TemporaryDirectory(prefix="tensora_") as tmp:
        tmpdir = Path(tmp)
        receptor_file = tmpdir / "receptor.pdbqt"
        ligand_file = tmpdir / "ligand.pdbqt"
        receptor_file.write_text(request.receptor_pdbqt, encoding="utf-8")
        ligand_file.write_text(request.ligand_pdbqt, encoding="utf-8")
        try:
            engine = Vina(sf_name="vina", cpu=request.cpu, seed=20261214, verbosity=0)
            engine.set_receptor(str(receptor_file))
            engine.set_ligand_from_file(str(ligand_file))
            engine.compute_vina_maps(
                center=[request.center_x, request.center_y, request.center_z],
                box_size=[request.size_x, request.size_y, request.size_z],
            )
            engine.dock(exhaustiveness=request.exhaustiveness, n_poses=request.num_modes)
            energies = engine.energies(n_poses=request.num_modes)
            scores = [{"pose": i + 1, "vina_score_kcal_mol": round(float(row[0]), 3)}
                      for i, row in enumerate(energies)]
        except Exception as exc:
            logger.exception("Vina docking failed")
            raise HTTPException(status_code=422, detail=f"AutoDock Vina could not complete docking: {str(exc)[:500]}")
    if not scores:
        raise HTTPException(status_code=500, detail="Vina returned no docking poses.")
    return {
        "status": "completed",
        "engine": "AutoDock Vina",
        "scoring_function": "vina",
        "best_pose": scores[0],
        "poses": scores,
        "interpretation": (
            "Vina scoring-function estimate for this prepared receptor/ligand and search box. "
            "It is not an experimental binding free energy, proof of binding, or clinical evidence."
        ),
        "preparation": "Input receptor and ligand supplied as prepared PDBQT; preparation provenance is caller-provided.",
        "parameters": {
            "exhaustiveness": request.exhaustiveness,
            "num_modes": request.num_modes,
            "cpu": request.cpu,
            "center": [request.center_x, request.center_y, request.center_z],
            "box_size": [request.size_x, request.size_y, request.size_z],
        },
        "timestamp": utc_now(),
    }


@app.get("/api/v1/verify/chsh")
async def verify_chsh():
    return {
        "S": None,
        "backend": None,
        "job_id": None,
        "status": "NOT_VERIFIED",
        "patent": None,
        "hardware_verified": False,
        "quantum_max": 2.828427,
        "classical_limit": 2.0,
        "app": "tensora",
        "message": "No live quantum hardware job result or independently checkable attestation is configured.",
        "timestamp": utc_now(),
    }


@app.get("/api/v1/apps/moleculemind/status")
async def app_status():
    return {
        "app": "tensora-backend",
        "status": "operational",
        "version": APP_VERSION,
        "rdkit_available": RDKIT_AVAILABLE,
        "vina_available": VINA_AVAILABLE,
        "quantum_verification": "NOT_CONFIGURED",
        "mps_engine": "NOT_IMPLEMENTED",
        "timestamp": utc_now(),
    }


@app.post("/api/v1/research/chat", dependencies=[Depends(require_api_key)])
async def research_chat(request: ResearchChatRequest):
    gateway = os.getenv("MINDTECH_GATEWAY_URL", "").strip().rstrip("/")
    if not gateway:
        raise HTTPException(status_code=503, detail="MINDTECH_GATEWAY_URL is not configured.")
    payload = {
        "prompt": request.prompt,
        "history": [{"role": m.role, "content": m.content} for m in request.history[-12:]],
        "system_prompt": request.system_prompt or (
            "You are Luvuno, the research assistant for TENSORA. "
            "Separate established evidence, computational predictions, and hypotheses. "
            "Never present docking scores as experimental binding energies or clinical advice."
        ),
    }
    headers = {}
    gateway_key = os.getenv("MINDTECH_GATEWAY_API_KEY", "").strip()
    if gateway_key:
        headers["X-API-Key"] = gateway_key
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{gateway}/api/chat", json=payload, headers=headers)
            response.raise_for_status()
            body = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"MindTech Gateway returned HTTP {exc.response.status_code}: {exc.response.text[:300]}")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="MindTech Intelligence Gateway could not be reached.")

    telemetry = body.get("telemetry", {}) or {}
    attestation = {
        "prompt_digest": sha256_digest({"prompt": request.prompt}),
        "history_turns": len(request.history),
        "gateway_reply_digest": sha256_digest({"reply": body.get("reply", "")}),
        "quantum_status": telemetry.get("quantum_status", "NOT_VERIFIED"),
        "chsh_s": telemetry.get("chsh_s", None),
        "timestamp": utc_now(),
    }
    return {
        "gateway": "MindTech Intelligence Router v6.1",
        "result": body,
        "attestation": attestation,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "10000")), reload=False)
