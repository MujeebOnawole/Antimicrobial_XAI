"""
xai_visualization.py

XAI visualization module for antimicrobial activity prediction.

Key Features:
- Murcko scaffold decomposition (matches model training)
- Substituent extraction with context (aromatic/aliphatic attachment)
- Logit-based attribution for BOTH scaffolds and substituents
- Adaptive tanh scaling for proper normalization
- p95 normalization for visualization
- Color-blind friendly scheme (Blue/Orange)
- Complete molecule coverage: scaffolds + substituents
- Excel export includes substituent data
"""

import math
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from IPython.display import display, HTML, SVG
import pandas as pd
import torch
from torch_geometric.data import Batch, Data
import os
from datetime import datetime
from collections import deque

# Color scheme (color-blind friendly)
BLUE = (31/255.0, 119/255.0, 180/255.0)   # Positive attribution
ORANGE = (1.0, 127/255.0, 14/255.0)        # Negative attribution


def calculate_attribution_logit(
    model,
    smiles: str,
    substructure: List[int],
    device: str
) -> Tuple[Optional[float], Optional[float]]:
    """
    Calculate logit differences for attribution scores.
    This matches the method used in predict.py.

    Args:
        model: The trained PyTorch model
        smiles: SMILES string
        substructure: List of atom indices to mask
        device: Device to perform computation on

    Returns:
        Tuple of (original_probability, logit_difference)
    """
    from build_data import construct_mol_graph_from_smiles

    if model is None:
        return None, None

    model.eval()
    try:
        # Construct graphs
        original_graph = construct_mol_graph_from_smiles(smiles, smask=[])
        masked_graph = construct_mol_graph_from_smiles(smiles, smask=substructure)

        if original_graph is None or masked_graph is None:
            return None, None

        with torch.no_grad():
            # Move graphs to correct device
            original_batch = Batch.from_data_list([original_graph]).to(device)
            masked_batch = Batch.from_data_list([masked_graph]).to(device)

            original_pred, _ = model(original_batch)
            masked_pred, _ = model(masked_batch)

            # Get probability for display
            original_prob = torch.sigmoid(original_pred).item()

            # For attribution: Return the RAW LOGIT difference (not probability!)
            logit_diff = original_pred.item() - masked_pred.item()

            return original_prob, logit_diff

    except Exception as e:
        return None, None


def extract_substituents_with_context(smiles: str, core_atoms: List[int]) -> List[Dict[str, Any]]:
    """
    Identify true medicinal chemistry substituents - terminal groups attached to a core scaffold.
    This matches the methodology in predict.py.

    Args:
        smiles: Molecule SMILES string
        core_atoms: List of atom indices that belong to the core scaffold

    Returns:
        List of dictionaries containing substituent information:
        - fragment_atoms: List of atom indices in the substituent
        - smiles: SMILES string of the substituent
        - attachment_atom: Core atom where substituent attaches
        - context: 'aromatic' or 'aliphatic' based on attachment point
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    core_set = set(core_atoms)
    all_idx = set(range(mol.GetNumAtoms()))
    non_core_idx = all_idx - core_set

    # Build atom connectivity map
    nbrs = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()]
            for a in mol.GetAtoms()}

    # Find attachment points: core atoms connected to non-core atoms
    attachment_points = {}
    for core_atom in core_set:
        for nbr in nbrs[core_atom]:
            if nbr in non_core_idx:
                if nbr not in attachment_points:
                    attachment_points[nbr] = core_atom

    # Collect substituent fragments
    visited = set()
    true_substituents = []

    for start_atom in attachment_points.keys():
        if start_atom in visited:
            continue

        # Do a BFS to find the connected substituent fragment
        fragment = set()
        queue = deque([start_atom])

        while queue:
            atom_idx = queue.popleft()
            fragment.add(atom_idx)
            visited.add(atom_idx)

            for neighbor in nbrs[atom_idx]:
                if neighbor in non_core_idx and neighbor not in fragment and neighbor not in visited:
                    queue.append(neighbor)

        # Get the attachment point
        attachment_atom = attachment_points[start_atom]

        # Determine if the attachment point is aromatic
        is_aromatic = mol.GetAtomWithIdx(attachment_atom).GetIsAromatic()
        context = 'aromatic' if is_aromatic else 'aliphatic'

        # Get SMILES for this fragment
        try:
            frag_smiles = Chem.MolFragmentToSmiles(
                mol, atomsToUse=list(fragment), kekuleSmiles=True
            )

            # Filter out suspicious fragments that are likely parts of rings
            suspicious_fragments = ['CCC', 'CC', 'C', 'c']
            if frag_smiles in suspicious_fragments:
                # Extra check: if this fragment is in a ring, skip it
                in_ring = any(mol.GetAtomWithIdx(idx).IsInRing() for idx in fragment)
                if in_ring:
                    continue

            true_substituents.append({
                'fragment_atoms': list(fragment),
                'smiles': frag_smiles,
                'attachment_atom': attachment_atom,
                'context': context
            })
        except Exception as e:
            pass  # Skip problematic substituents

    return true_substituents


def compute_individual_model_predictions(
    smiles: str,
    manager,
    pathogen_code: str
) -> Dict[str, Any]:
    """
    Compute predictions from each individual model in the ensemble.

    Returns:
        Dictionary with individual model predictions and statistics
    """
    if pathogen_code not in manager.loaded_managers:
        if not manager.load_pathogen_model(pathogen_code):
            return {'error': 'Failed to load model'}

    manager_data = manager.loaded_managers[pathogen_code]
    models = manager_data['models']
    threshold = manager_data['threshold']
    device = manager.device

    individual_preds = []
    for i, model_info in enumerate(models):
        model = model_info['model']
        prob, _ = calculate_attribution_logit(model, smiles, [], device)
        if prob is not None:
            classification = 'ACTIVE' if prob >= threshold else 'INACTIVE'
            individual_preds.append({
                'model_idx': i + 1,
                'model_name': f"Model {i+1} (fold {model_info.get('fold', i)})",
                'probability': prob,
                'classification': classification,
                'above_threshold': prob >= threshold
            })

    # Calculate statistics
    if individual_preds:
        probs = [p['probability'] for p in individual_preds]
        active_count = sum(1 for p in individual_preds if p['above_threshold'])

        return {
            'individual_predictions': individual_preds,
            'ensemble_mean': float(np.mean(probs)),
            'ensemble_std': float(np.std(probs)),
            'ensemble_min': float(np.min(probs)),
            'ensemble_max': float(np.max(probs)),
            'active_count': active_count,
            'inactive_count': len(individual_preds) - active_count,
            'agreement_ratio': max(active_count, len(individual_preds) - active_count) / len(individual_preds),
            'threshold': threshold
        }

    return {'error': 'No predictions available'}


def compute_full_attributions(
    smiles: str,
    manager,
    pathogen_code: str
) -> Tuple[float, List[Dict], List[Dict], str]:
    """
    Compute BOTH scaffold AND substituent attributions using the SAME method as predict.py:
    1. Logit differences (not probabilities)
    2. Adaptive tanh scaling
    3. Substituent extraction and attribution

    Returns:
        Tuple of (base_prediction, scaffold_data, substituent_data, agreement)
    """
    from build_data import return_murcko_leaf_structure

    # Get manager data
    if pathogen_code not in manager.loaded_managers:
        if not manager.load_pathogen_model(pathogen_code):
            return 0.0, [], [], 'N/A'

    manager_data = manager.loaded_managers[pathogen_code]
    models = manager_data['models']
    threshold = manager_data['threshold']
    device = manager.device

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0, [], [], 'N/A'

    # Check if molecule has rings (required for Murcko)
    if mol.GetRingInfo().NumRings() == 0:
        return 0.0, [], [], 'N/A'

    # Get Murcko substructures
    try:
        murcko_info = return_murcko_leaf_structure(smiles)
        subs_dict = murcko_info.get('substructure', {})
    except Exception:
        return 0.0, [], [], 'N/A'

    if not subs_dict:
        return 0.0, [], [], 'N/A'

    # Step 1: Get base prediction (ensemble average)
    base_probs = []
    for model_info in models:
        model = model_info['model']
        prob, _ = calculate_attribution_logit(model, smiles, [], device)
        if prob is not None:
            base_probs.append(prob)

    if not base_probs:
        return 0.0, [], [], 'N/A'

    base_pred = float(np.mean(base_probs))

    # Step 2: Collect all logit differences for all scaffolds
    scaffold_diffs = []
    scaffold_atoms = []
    scaffold_smis = []

    for idx, atoms in subs_dict.items():
        atoms = list(map(int, atoms))

        # Get scaffold SMILES
        try:
            scf_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, kekuleSmiles=True)
            if ':' in scf_smi or '*' in scf_smi:
                continue
        except:
            continue

        # Collect logit differences from ALL models for this scaffold
        model_diffs = []
        for model_info in models:
            model = model_info['model']
            _, diff = calculate_attribution_logit(model, smiles, atoms, device)
            if diff is not None:
                model_diffs.append(diff)

        if not model_diffs:
            continue

        mean_diff = float(np.mean(model_diffs))
        scaffold_diffs.append(mean_diff)
        scaffold_atoms.append(atoms)
        scaffold_smis.append(scf_smi)

    if not scaffold_diffs:
        return base_pred, [], [], 'N/A'

    # Step 3: Determine adaptive scaling factor based on max difference
    # Include substituent diffs in the max calculation for consistent scaling
    all_diffs = scaffold_diffs.copy()

    # Pre-collect substituent diffs to include in scaling
    all_substituents_raw = []
    for atoms in scaffold_atoms:
        raw_subs = extract_substituents_with_context(smiles, atoms)
        for sub in raw_subs:
            sub_diffs = []
            for model_info in models:
                model = model_info['model']
                _, sub_diff = calculate_attribution_logit(model, smiles, sub['fragment_atoms'], device)
                if sub_diff is not None:
                    sub_diffs.append(sub_diff)
            if sub_diffs:
                mean_sub_diff = float(np.mean(sub_diffs))
                all_diffs.append(mean_sub_diff)
                all_substituents_raw.append({
                    'sub_info': sub,
                    'mean_diff': mean_sub_diff,
                    'parent_scaffold_atoms': atoms
                })

    # Calculate adaptive scaling using ALL diffs (scaffolds + substituents)
    max_diff = max(abs(diff) for diff in all_diffs) + 1e-6
    alpha = 1.0 / max_diff

    # Step 4: Apply tanh with adaptive scaling to get final attributions
    # Since tanh(1.0) ≈ 0.76, scale to utilize full [-1, +1] range
    scaling_factor = 1.0 / 0.76
    scaffold_attrs = [math.tanh(alpha * diff) * scaling_factor for diff in scaffold_diffs]

    # Build scaffold results
    scaffold_results = []
    for i, (atoms, scf_smi, attr) in enumerate(zip(scaffold_atoms, scaffold_smis, scaffold_attrs)):
        # Determine impact
        if attr > 0.3:
            impact = 'Strongly increases activity'
        elif attr > 0.1:
            impact = 'Increases activity'
        elif attr < -0.3:
            impact = 'Strongly decreases activity'
        elif attr < -0.1:
            impact = 'Decreases activity'
        else:
            impact = 'Minimal impact'

        scaffold_results.append({
            'type': 'scaffold',
            'substructure': scf_smi,
            'atoms': atoms,
            'attribution': float(attr),
            'attribution_per_atom': float(attr) / len(atoms) if atoms else 0.0,
            'impact': impact,
            'raw_logit_diff': scaffold_diffs[i],
        })

    # Sort scaffolds by absolute attribution
    scaffold_results.sort(key=lambda x: abs(x['attribution']), reverse=True)

    # Step 5: Process substituents with the same adaptive scaling
    substituent_results = []
    for sub_raw in all_substituents_raw:
        sub_info = sub_raw['sub_info']
        mean_sub_diff = sub_raw['mean_diff']
        parent_atoms = sub_raw['parent_scaffold_atoms']

        # Apply same adaptive scaling to substituents
        sub_attr = math.tanh(alpha * mean_sub_diff) * scaling_factor

        # Determine impact
        if sub_attr > 0.3:
            impact = 'Strongly increases activity'
        elif sub_attr > 0.1:
            impact = 'Increases activity'
        elif sub_attr < -0.3:
            impact = 'Strongly decreases activity'
        elif sub_attr < -0.1:
            impact = 'Decreases activity'
        else:
            impact = 'Minimal impact'

        # Get parent scaffold SMILES
        try:
            parent_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=parent_atoms, kekuleSmiles=True)
        except:
            parent_smi = "Unknown"

        substituent_results.append({
            'type': 'substituent',
            'substructure': sub_info['smiles'],
            'atoms': sub_info['fragment_atoms'],
            'attribution': float(sub_attr),
            'attribution_per_atom': float(sub_attr) / len(sub_info['fragment_atoms']) if sub_info['fragment_atoms'] else 0.0,
            'impact': impact,
            'raw_logit_diff': mean_sub_diff,
            'context': sub_info['context'],
            'attachment_atom': sub_info['attachment_atom'],
            'parent_scaffold': parent_smi
        })

    # Sort substituents by absolute attribution
    substituent_results.sort(key=lambda x: abs(x['attribution']), reverse=True)

    # Calculate agreement
    all_attrs = [r['attribution'] for r in scaffold_results] + [r['attribution'] for r in substituent_results]
    mean_attr = float(np.mean(all_attrs)) if all_attrs else 0
    is_active = base_pred >= threshold
    if (is_active and mean_attr > 0) or (not is_active and mean_attr < 0):
        agreement = 'AGREE'
    else:
        agreement = 'DISAGREE'

    return base_pred, scaffold_results, substituent_results, agreement


def compute_individual_model_attributions(
    smiles: str,
    manager,
    pathogen_code: str
) -> Dict[str, Any]:
    """
    Compute attributions from each individual model in the ensemble.
    Includes both scaffolds and substituents.

    Returns:
        Dictionary with individual model attributions and ensemble average
    """
    from build_data import return_murcko_leaf_structure

    if pathogen_code not in manager.loaded_managers:
        if not manager.load_pathogen_model(pathogen_code):
            return {'error': 'Failed to load model'}

    manager_data = manager.loaded_managers[pathogen_code]
    models = manager_data['models']
    device = manager.device

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {'error': 'Invalid SMILES'}

    # Check if molecule has rings (required for Murcko)
    if mol.GetRingInfo().NumRings() == 0:
        return {'error': 'No rings - Murcko requires rings'}

    # Get Murcko substructures
    try:
        murcko_info = return_murcko_leaf_structure(smiles)
        subs_dict = murcko_info.get('substructure', {})
    except Exception:
        return {'error': 'Murcko decomposition failed'}

    if not subs_dict:
        return {'error': 'No scaffolds found'}

    # Process scaffolds
    scaffold_info = []
    for idx, atoms in subs_dict.items():
        atoms = list(map(int, atoms))
        try:
            scf_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, kekuleSmiles=True)
            if ':' in scf_smi or '*' in scf_smi:
                continue
        except:
            continue
        scaffold_info.append({'smiles': scf_smi, 'atoms': atoms, 'type': 'scaffold'})

    # Process substituents
    substituent_info = []
    all_scaffold_atoms = set()
    for scf in scaffold_info:
        all_scaffold_atoms.update(scf['atoms'])

    # Get substituents from all scaffolds combined
    all_subs = extract_substituents_with_context(smiles, list(all_scaffold_atoms))
    for sub in all_subs:
        substituent_info.append({
            'smiles': sub['smiles'],
            'atoms': sub['fragment_atoms'],
            'type': 'substituent',
            'context': sub['context']
        })

    all_structures = scaffold_info + substituent_info

    if not all_structures:
        return {'error': 'No valid structures'}

    # Collect attributions per model per structure
    individual_attributions = []

    for model_idx, model_info in enumerate(models):
        model = model_info['model']
        model_result = {
            'model_idx': model_idx + 1,
            'model_name': f"Model {model_idx+1}",
            'scaffolds': [],
            'substituents': []
        }

        # Collect all diffs for this model
        all_diffs = []
        structure_diffs = []

        for struct in all_structures:
            _, diff = calculate_attribution_logit(model, smiles, struct['atoms'], device)
            if diff is not None:
                all_diffs.append(diff)
                structure_diffs.append(diff)
            else:
                structure_diffs.append(0.0)

        # Apply adaptive tanh scaling per model
        if all_diffs:
            max_diff = max(abs(d) for d in all_diffs) + 1e-6
            alpha = 1.0 / max_diff
            scaling_factor = 1.0 / 0.76  # Since tanh(1.0) ≈ 0.76, scale to full [-1, +1]

            for i, struct in enumerate(all_structures):
                attr = math.tanh(alpha * structure_diffs[i]) * scaling_factor
                entry = {
                    'smiles': struct['smiles'],
                    'atoms': struct['atoms'],
                    'raw_logit_diff': structure_diffs[i],
                    'attribution': attr
                }
                if struct['type'] == 'scaffold':
                    model_result['scaffolds'].append(entry)
                else:
                    entry['context'] = struct.get('context', 'unknown')
                    model_result['substituents'].append(entry)

        individual_attributions.append(model_result)

    # Compute ensemble attributions
    ensemble_scaffolds = []
    ensemble_substituents = []

    # Process scaffolds
    for scf_idx, scf in enumerate(scaffold_info):
        model_attrs = []
        model_diffs = []
        for ind in individual_attributions:
            if scf_idx < len(ind['scaffolds']):
                model_attrs.append(ind['scaffolds'][scf_idx]['attribution'])
                model_diffs.append(ind['scaffolds'][scf_idx]['raw_logit_diff'])

        if model_attrs:
            ensemble_scaffolds.append({
                'smiles': scf['smiles'],
                'atoms': scf['atoms'],
                'type': 'scaffold',
                'ensemble_attribution': float(np.mean(model_attrs)),
                'attribution_std': float(np.std(model_attrs)),
                'attribution_min': float(np.min(model_attrs)),
                'attribution_max': float(np.max(model_attrs)),
                'raw_logit_diff_mean': float(np.mean(model_diffs)),
                'individual_attributions': model_attrs
            })

    # Process substituents
    for sub_idx, sub in enumerate(substituent_info):
        model_attrs = []
        model_diffs = []
        for ind in individual_attributions:
            if sub_idx < len(ind['substituents']):
                model_attrs.append(ind['substituents'][sub_idx]['attribution'])
                model_diffs.append(ind['substituents'][sub_idx]['raw_logit_diff'])

        if model_attrs:
            ensemble_substituents.append({
                'smiles': sub['smiles'],
                'atoms': sub['atoms'],
                'type': 'substituent',
                'context': sub.get('context', 'unknown'),
                'ensemble_attribution': float(np.mean(model_attrs)),
                'attribution_std': float(np.std(model_attrs)),
                'attribution_min': float(np.min(model_attrs)),
                'attribution_max': float(np.max(model_attrs)),
                'raw_logit_diff_mean': float(np.mean(model_diffs)),
                'individual_attributions': model_attrs
            })

    return {
        'individual_attributions': individual_attributions,
        'ensemble_scaffolds': ensemble_scaffolds,
        'ensemble_substituents': ensemble_substituents,
        'scaffold_info': scaffold_info,
        'substituent_info': substituent_info,
        'n_models': len(models),
        'n_scaffolds': len(scaffold_info),
        'n_substituents': len(substituent_info)
    }


def fragments_to_atom_scores(scaffold_data: List[Dict], substituent_data: List[Dict], num_atoms: int) -> np.ndarray:
    """
    Convert fragment-level attributions (scaffolds + substituents) to per-atom scores.
    Each fragment's attribution is distributed equally among its atoms.
    """
    atom_scores = np.zeros(num_atoms, dtype=float)

    # Process scaffolds
    for frag in scaffold_data:
        atoms = frag.get('atoms', [])
        attribution = frag.get('attribution', 0.0)

        if atoms and attribution != 0:
            per_atom_value = float(attribution) / len(atoms)
            for atom_idx in atoms:
                if 0 <= atom_idx < num_atoms:
                    atom_scores[atom_idx] += per_atom_value

    # Process substituents
    for frag in substituent_data:
        atoms = frag.get('atoms', [])
        attribution = frag.get('attribution', 0.0)

        if atoms and attribution != 0:
            per_atom_value = float(attribution) / len(atoms)
            for atom_idx in atoms:
                if 0 <= atom_idx < num_atoms:
                    atom_scores[atom_idx] += per_atom_value

    return atom_scores


def draw_molecule_with_attribution(
    mol,
    atom_scores: np.ndarray,
    width: int = 800,
    height: int = 500,
) -> str:
    """
    Draw molecule with atom-level attribution coloring.
    Uses p95 normalization for robust intensity scaling.

    Returns: SVG string
    """
    # Ensure 2D coordinates
    if mol.GetNumConformers() == 0:
        AllChem.Compute2DCoords(mol)

    # p95 normalization for robust scaling
    abs_vals = np.abs(atom_scores)
    p95 = np.percentile(abs_vals, 95) if abs_vals.size and abs_vals.max() > 0 else 1e-9
    denom = max(1e-9, p95)

    atom_cols = {}
    atom_rads = {}
    bond_cols = {}

    # Color atoms based on attribution
    for i, s in enumerate(atom_scores):
        if abs(s) < 1e-9:
            continue

        # Normalize and apply gamma correction for visual contrast
        inten = min(abs(s) / denom, 1.0)
        inten = pow(inten, 0.6)  # gamma < 1 boosts mid-range intensities

        base = BLUE if s > 0 else ORANGE
        # Blend with white based on intensity
        c = (1.0*(1-inten) + base[0]*inten,
             1.0*(1-inten) + base[1]*inten,
             1.0*(1-inten) + base[2]*inten)
        atom_cols[i] = c
        atom_rads[i] = 0.3 + 0.5 * inten  # Scale radius with intensity (0.3-0.8)

    # Color bonds if either end is highlighted
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        e = bond.GetEndAtomIdx()
        if a in atom_cols or e in atom_cols:
            bond_cols[bond.GetIdx()] = atom_cols.get(a, atom_cols.get(e))

    # Create drawer
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fillHighlights = True
    opts.highlightBondWidthMult = 25

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=list(atom_cols.keys()),
        highlightBonds=list(bond_cols.keys()),
        highlightAtomColors=atom_cols,
        highlightBondColors=bond_cols,
        highlightAtomRadii=atom_rads,
    )
    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def create_prediction_card_v3(
    pathogen_name: str,
    pathogen_color: str,
    prediction: float,
    threshold: float,
    n_models: int,
    classification: str,
    agreement: str,
    mean_scaffold_attr: float,
    mean_substituent_attr: float,
    n_scaffolds: int,
    n_substituents: int,
    pred_std: float = 0.0,
    pred_min: float = 0.0,
    pred_max: float = 0.0
) -> str:
    """Create HTML card with prediction details - v3 with scaffold/substituent breakdown."""
    is_active = classification == 'ACTIVE'

    if is_active:
        bg_color = '#c8e6c9'
        border_color = '#2e7d32'
        text_color = '#1b5e20'
        status_icon = '&#x2713;'
    else:
        bg_color = '#ffcdd2'
        border_color = '#c62828'
        text_color = '#b71c1c'
        status_icon = '&#x2717;'

    if agreement == 'AGREE':
        agree_color = '#2e7d32'
        agree_icon = '&#x2713;'
        agree_bg = '#a5d6a7'
    elif agreement == 'DISAGREE':
        agree_color = '#c62828'
        agree_icon = '&#x2717;'
        agree_bg = '#ef9a9a'
    else:
        agree_color = '#616161'
        agree_icon = '?'
        agree_bg = '#e0e0e0'

    # Create range display
    range_display = ""
    if pred_std > 0:
        range_display = f"""
            <div style='font-size:11px; color:#333; margin-top:4px;'>
                Range: [{pred_min:.4f} - {pred_max:.4f}]<br>
                Std: +/-{pred_std:.4f}
            </div>
        """

    html = f"""
    <div style='background:{bg_color}; border:3px solid {border_color}; padding:20px; border-radius:12px; margin:10px 0; font-family:Arial, sans-serif;'>
        <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
            <div>
                <h2 style='color:{pathogen_color}; margin:0 0 10px 0; font-size:24px; text-shadow: 1px 1px 2px rgba(0,0,0,0.1);'>{pathogen_name}</h2>
                <div style='font-size:32px; font-weight:bold; color:{text_color};'>
                    {status_icon} {classification}
                </div>
            </div>
            <div style='text-align:right; background:rgba(255,255,255,0.7); padding:12px 16px; border-radius:8px;'>
                <div style='font-size:13px; color:#333; font-weight:bold;'>Ensemble Prediction</div>
                <div style='font-size:28px; font-weight:bold; color:#000;'>{prediction:.4f}</div>
                <div style='font-size:12px; color:#444;'>n={n_models} models | Threshold: {threshold:.3f}</div>
                {range_display}
            </div>
        </div>
        <hr style='border:none; border-top:2px solid rgba(0,0,0,0.2); margin:15px 0;'>
        <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;'>
            <div style='display:flex; align-items:center; gap:15px;'>
                <div style='font-weight:bold; color:#333;'>Agreement:</div>
                <div style='background:{agree_bg}; border:2px solid {agree_color}; border-radius:8px; padding:8px 14px;'>
                    <span style='color:{agree_color}; font-weight:bold; font-size:18px;'>
                        {agree_icon} {agreement}
                    </span>
                </div>
            </div>
            <div style='display:flex; gap:20px;'>
                <div style='text-align:center; background:rgba(255,255,255,0.5); padding:8px 12px; border-radius:6px;'>
                    <div style='font-size:11px; color:#555;'>Scaffolds ({n_scaffolds})</div>
                    <div style='font-size:16px; font-weight:bold; color:{"#1f77b4" if mean_scaffold_attr > 0 else "#ff7f0e" if mean_scaffold_attr < 0 else "#666"};'>{mean_scaffold_attr:+.3f}</div>
                </div>
                <div style='text-align:center; background:rgba(255,255,255,0.5); padding:8px 12px; border-radius:6px;'>
                    <div style='font-size:11px; color:#555;'>Substituents ({n_substituents})</div>
                    <div style='font-size:16px; font-weight:bold; color:{"#1f77b4" if mean_substituent_attr > 0 else "#ff7f0e" if mean_substituent_attr < 0 else "#666"};'>{mean_substituent_attr:+.3f}</div>
                </div>
            </div>
        </div>
    </div>
    """
    return html


def visualize_molecule_attribution_v3(
    smiles: str,
    scaffold_data: List[Dict],
    substituent_data: List[Dict],
    base_pred: float,
    max_items: int = 10
) -> None:
    """
    Visualize molecule with BOTH scaffold AND substituent attribution overlay.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("Invalid SMILES - cannot visualize")
        return

    if not scaffold_data and not substituent_data:
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(600, 400)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        display(SVG(drawer.GetDrawingText()))
        print("No attribution data available.")
        return

    # Create scaffold summary table
    if scaffold_data:
        print(f"\n SCAFFOLDS (Ring Systems + Linkers):")
        print("-" * 60)
        summary_data = []
        for frag in scaffold_data[:max_items]:
            attr = frag['attribution']
            summary_data.append({
                'Type': 'Scaffold',
                'Substructure': frag['substructure'][:30] + ('...' if len(frag['substructure']) > 30 else ''),
                'Attribution': f"{attr:+.3f}",
                'Atoms': len(frag.get('atoms', [])),
                'Impact': frag['impact']
            })
        display(pd.DataFrame(summary_data))

    # Create substituent summary table
    if substituent_data:
        print(f"\n SUBSTITUENTS (Side Chains):")
        print("-" * 60)
        summary_data = []
        for frag in substituent_data[:max_items]:
            attr = frag['attribution']
            summary_data.append({
                'Type': 'Substituent',
                'Substructure': frag['substructure'][:30] + ('...' if len(frag['substructure']) > 30 else ''),
                'Attribution': f"{attr:+.3f}",
                'Atoms': len(frag.get('atoms', [])),
                'Context': frag.get('context', 'N/A'),
                'Impact': frag['impact']
            })
        display(pd.DataFrame(summary_data))

    # Convert to atom scores (BOTH scaffolds and substituents)
    num_atoms = mol.GetNumAtoms()
    atom_scores = fragments_to_atom_scores(scaffold_data, substituent_data, num_atoms)

    # Draw molecule with attribution
    print("\n" + "="*70)
    print("Molecule Visualization (Full Attribution: Scaffolds + Substituents)")
    print("="*70)

    svg = draw_molecule_with_attribution(mol, atom_scores, width=800, height=500)
    display(SVG(svg))

    # Summary statistics
    pos_count = int(np.sum(atom_scores > 0.01))
    neg_count = int(np.sum(atom_scores < -0.01))
    neutral_count = num_atoms - pos_count - neg_count

    # Coverage calculation
    scaffold_atoms = set()
    for s in scaffold_data:
        scaffold_atoms.update(s.get('atoms', []))
    substituent_atoms = set()
    for s in substituent_data:
        substituent_atoms.update(s.get('atoms', []))
    total_covered = len(scaffold_atoms | substituent_atoms)
    coverage_pct = (total_covered / num_atoms) * 100 if num_atoms > 0 else 0

    print("\nSummary Statistics:")
    print(f"  Total atoms: {num_atoms}")
    print(f"  Atoms covered: {total_covered} ({coverage_pct:.1f}%)")
    print(f"    - By scaffolds: {len(scaffold_atoms)}")
    print(f"    - By substituents: {len(substituent_atoms)}")
    print(f"  Positive attributions (blue): {pos_count}")
    print(f"  Negative attributions (orange): {neg_count}")
    print(f"  Neutral: {neutral_count}")
    print(f"\n  Scaffolds: {len(scaffold_data)} | Substituents: {len(substituent_data)}")

    strong_pos_scf = sum(1 for f in scaffold_data if f['attribution'] > 0.3)
    strong_neg_scf = sum(1 for f in scaffold_data if f['attribution'] < -0.3)
    strong_pos_sub = sum(1 for f in substituent_data if f['attribution'] > 0.3)
    strong_neg_sub = sum(1 for f in substituent_data if f['attribution'] < -0.3)

    print(f"  Strong positive scaffolds (> +0.3): {strong_pos_scf}")
    print(f"  Strong negative scaffolds (< -0.3): {strong_neg_scf}")
    print(f"  Strong positive substituents (> +0.3): {strong_pos_sub}")
    print(f"  Strong negative substituents (< -0.3): {strong_neg_sub}")


def display_color_legend_v3():
    """Display improved color legend with better visibility."""
    display(HTML("""
    <div style='margin-top:25px; padding:20px; background:#1a1a2e; border-radius:12px; font-size:14px; color:#fff;'>
        <h4 style='margin:0 0 15px 0; color:#fff; font-size:16px;'>Attribution Color Legend</h4>
        <div style='display:flex; gap:40px; flex-wrap:wrap;'>
            <div style='display:flex; align-items:center;'>
                <span style='display:inline-block; width:30px; height:30px; background:rgb(31,119,180); border-radius:6px; vertical-align:middle; border:2px solid #fff; box-shadow:0 2px 4px rgba(0,0,0,0.3);'></span>
                <span style='margin-left:12px;'><b>Blue</b> = Positive attribution (increases activity)</span>
            </div>
            <div style='display:flex; align-items:center;'>
                <span style='display:inline-block; width:30px; height:30px; background:rgb(255,127,14); border-radius:6px; vertical-align:middle; border:2px solid #fff; box-shadow:0 2px 4px rgba(0,0,0,0.3);'></span>
                <span style='margin-left:12px;'><b>Orange</b> = Negative attribution (decreases activity)</span>
            </div>
        </div>
        <div style='margin-top:15px; padding-top:15px; border-top:1px solid #333;'>
            <div style='display:flex; gap:30px; flex-wrap:wrap; font-size:12px; color:#aaa;'>
                <div><b>Scaffolds:</b> Ring systems + linkers between rings</div>
                <div><b>Substituents:</b> Side chains attached to scaffolds</div>
            </div>
        </div>
        <div style='margin-top:10px; font-size:12px; color:#888;'>
            <b>Attribution Scale:</b> Range [-1, +1] after adaptive tanh scaling |
            <b>Intensity:</b> Darker = stronger effect
        </div>
    </div>
    """))


def export_results_to_excel_v3(
    smiles: str,
    results: Dict[str, Any],
    pred_details: Dict[str, Dict],
    attr_details: Dict[str, Dict],
    output_dir: str = ".",
    prefix: str = "xai_results"
) -> str:
    """
    Export predictions and attributions to Excel file with 6 sheets.
    v3: Includes BOTH scaffolds AND substituents.

    Sheets:
    1. Ensemble - Combined ensemble predictions, scaffolds, and substituents
    2-6. Model_1 through Model_5 - Individual model data

    Returns:
        Path to the created Excel file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = os.path.join(output_dir, f"{prefix}_{timestamp}.xlsx")

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # =====================================================================
        # Sheet 1: Ensemble (predictions + scaffolds + substituents)
        # =====================================================================
        ensemble_pred_rows = []
        ensemble_scaffold_rows = []
        ensemble_substituent_rows = []

        for code, result in results.items():
            if 'error' in result:
                continue

            # Ensemble prediction row
            ensemble_pred_rows.append({
                'SMILES': smiles,
                'Pathogen': code,
                'Ensemble_Prediction': result['prediction'],
                'Threshold': result['threshold'],
                'Classification': result['classification'],
                'Pred_Expl_Agreement': result['agreement'],
                'Mean_Scaffold_Attribution': result.get('mean_scaffold_attr', 0),
                'Mean_Substituent_Attribution': result.get('mean_substituent_attr', 0),
                'N_Scaffolds': result.get('n_scaffolds', 0),
                'N_Substituents': result.get('n_substituents', 0),
                'N_Models': result['n_models'],
                'Pred_Std': result.get('pred_std', 0),
                'Pred_Min': result.get('pred_min', result['prediction']),
                'Pred_Max': result.get('pred_max', result['prediction'])
            })

            # Ensemble scaffold rows
            for frag in result.get('scaffold_data', []):
                ensemble_scaffold_rows.append({
                    'SMILES': smiles,
                    'Pathogen': code,
                    'Type': 'Scaffold',
                    'Substructure_SMILES': frag['substructure'],
                    'Atom_Indices': str(frag['atoms']),
                    'N_Atoms': len(frag['atoms']),
                    'Ensemble_Attribution': frag['attribution'],
                    'Raw_Logit_Diff': frag['raw_logit_diff'],
                    'Impact': frag['impact']
                })

            # Ensemble substituent rows
            for frag in result.get('substituent_data', []):
                ensemble_substituent_rows.append({
                    'SMILES': smiles,
                    'Pathogen': code,
                    'Type': 'Substituent',
                    'Substructure_SMILES': frag['substructure'],
                    'Atom_Indices': str(frag['atoms']),
                    'N_Atoms': len(frag['atoms']),
                    'Ensemble_Attribution': frag['attribution'],
                    'Raw_Logit_Diff': frag['raw_logit_diff'],
                    'Context': frag.get('context', 'N/A'),
                    'Parent_Scaffold': frag.get('parent_scaffold', 'N/A'),
                    'Impact': frag['impact']
                })

        # Write ensemble sheet
        if ensemble_pred_rows:
            pred_df = pd.DataFrame(ensemble_pred_rows)
            scaffold_df = pd.DataFrame(ensemble_scaffold_rows) if ensemble_scaffold_rows else pd.DataFrame()
            substituent_df = pd.DataFrame(ensemble_substituent_rows) if ensemble_substituent_rows else pd.DataFrame()

            # Write predictions
            pred_df.to_excel(writer, sheet_name='Ensemble', index=False, startrow=0)
            current_row = len(pred_df) + 2

            # Write scaffolds
            if not scaffold_df.empty:
                header_df = pd.DataFrame([['--- SCAFFOLD ATTRIBUTIONS ---'] + [''] * (len(scaffold_df.columns) - 1)],
                                        columns=scaffold_df.columns)
                header_df.to_excel(writer, sheet_name='Ensemble', index=False, header=False, startrow=current_row)
                scaffold_df.to_excel(writer, sheet_name='Ensemble', index=False, startrow=current_row + 1)
                current_row += len(scaffold_df) + 3

            # Write substituents
            if not substituent_df.empty:
                header_df = pd.DataFrame([['--- SUBSTITUENT ATTRIBUTIONS ---'] + [''] * (len(substituent_df.columns) - 1)],
                                        columns=substituent_df.columns)
                header_df.to_excel(writer, sheet_name='Ensemble', index=False, header=False, startrow=current_row)
                substituent_df.to_excel(writer, sheet_name='Ensemble', index=False, startrow=current_row + 1)

        # =====================================================================
        # Sheets 2-6: Individual Models
        # =====================================================================
        n_models = 5

        for model_idx in range(n_models):
            model_name = f"Model_{model_idx + 1}"
            model_pred_rows = []
            model_scaffold_rows = []
            model_substituent_rows = []

            for code in results.keys():
                if 'error' in results.get(code, {}):
                    continue

                # Get individual prediction
                pred_data = pred_details.get(code, {})
                if 'individual_predictions' in pred_data:
                    preds = pred_data['individual_predictions']
                    if model_idx < len(preds):
                        pred = preds[model_idx]
                        model_pred_rows.append({
                            'SMILES': smiles,
                            'Pathogen': code,
                            'Model': model_name,
                            'Probability': pred['probability'],
                            'Classification': pred['classification'],
                            'Threshold': pred_data['threshold'],
                            'Diff_From_Threshold': pred['probability'] - pred_data['threshold']
                        })

                # Get individual attributions
                attr_data = attr_details.get(code, {})
                if 'individual_attributions' in attr_data:
                    indiv_attrs = attr_data['individual_attributions']
                    if model_idx < len(indiv_attrs):
                        model_attr = indiv_attrs[model_idx]

                        # Scaffolds
                        for scf in model_attr.get('scaffolds', []):
                            model_scaffold_rows.append({
                                'SMILES': smiles,
                                'Pathogen': code,
                                'Model': model_name,
                                'Type': 'Scaffold',
                                'Substructure_SMILES': scf['smiles'],
                                'Atom_Indices': str(scf['atoms']),
                                'Attribution': scf.get('attribution', 0),
                                'Raw_Logit_Diff': scf.get('raw_logit_diff', 0)
                            })

                        # Substituents
                        for sub in model_attr.get('substituents', []):
                            model_substituent_rows.append({
                                'SMILES': smiles,
                                'Pathogen': code,
                                'Model': model_name,
                                'Type': 'Substituent',
                                'Substructure_SMILES': sub['smiles'],
                                'Atom_Indices': str(sub['atoms']),
                                'Attribution': sub.get('attribution', 0),
                                'Raw_Logit_Diff': sub.get('raw_logit_diff', 0),
                                'Context': sub.get('context', 'N/A')
                            })

            # Write this model's sheet
            if model_pred_rows:
                pred_df = pd.DataFrame(model_pred_rows)
                scaffold_df = pd.DataFrame(model_scaffold_rows) if model_scaffold_rows else pd.DataFrame()
                substituent_df = pd.DataFrame(model_substituent_rows) if model_substituent_rows else pd.DataFrame()

                pred_df.to_excel(writer, sheet_name=model_name, index=False, startrow=0)
                current_row = len(pred_df) + 2

                if not scaffold_df.empty:
                    header_df = pd.DataFrame([['--- SCAFFOLD ATTRIBUTIONS ---'] + [''] * (len(scaffold_df.columns) - 1)],
                                            columns=scaffold_df.columns)
                    header_df.to_excel(writer, sheet_name=model_name, index=False, header=False, startrow=current_row)
                    scaffold_df.to_excel(writer, sheet_name=model_name, index=False, startrow=current_row + 1)
                    current_row += len(scaffold_df) + 3

                if not substituent_df.empty:
                    header_df = pd.DataFrame([['--- SUBSTITUENT ATTRIBUTIONS ---'] + [''] * (len(substituent_df.columns) - 1)],
                                            columns=substituent_df.columns)
                    header_df.to_excel(writer, sheet_name=model_name, index=False, header=False, startrow=current_row)
                    substituent_df.to_excel(writer, sheet_name=model_name, index=False, startrow=current_row + 1)

    print(f"  Saved: {excel_path}")
    return excel_path


def analyze_molecule_v3(
    smiles: str,
    pathogens: List[str],
    manager,
    show_attributions: bool = True,
    show_individual_models: bool = False,
    save_excel: bool = False,
    output_dir: str = "."
) -> Dict[str, Any]:
    """
    Main analysis function v3 with FULL molecule coverage (scaffolds + substituents).

    Args:
        smiles: SMILES string of molecule
        pathogens: List of pathogen codes ['SA', 'EC', 'CA']
        manager: EnsembleModelManager instance
        show_attributions: Whether to display attribution visualizations
        show_individual_models: Whether to show individual model breakdown
        save_excel: Whether to save results to Excel
        output_dir: Directory for Excel output

    Returns:
        Dictionary with results for each pathogen
    """
    from xai_antimicrobial_helper import PATHOGEN_CONFIGS

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("Invalid SMILES string")
        return {'error': 'Invalid SMILES'}

    valid_pathogens = [p for p in pathogens if p in PATHOGEN_CONFIGS]
    if not valid_pathogens:
        print("No valid pathogen codes. Use 'SA', 'EC', or 'CA'.")
        return {'error': 'Invalid pathogen codes'}

    print("="*70)
    print(f" SMILES: {smiles}")
    print(f" Atoms: {mol.GetNumAtoms()} | Bonds: {mol.GetNumBonds()}")
    print("="*70)

    # Display base molecule
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(500, 350)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    display(HTML(f"<div style='text-align:center; margin:20px 0;'>{drawer.GetDrawingText()}</div>"))

    results = {}
    pred_details = {}
    attr_details = {}

    print("\n Making ensemble predictions with FULL attribution (Scaffolds + Substituents)...")
    print(" (Using logit differences + adaptive tanh scaling)")

    for code in valid_pathogens:
        config = PATHOGEN_CONFIGS[code]

        # Compute FULL attributions (scaffolds + substituents)
        base_pred, scaffold_data, substituent_data, agreement = compute_full_attributions(
            smiles, manager, code
        )

        # Get individual model predictions
        pred_data = compute_individual_model_predictions(smiles, manager, code)
        pred_details[code] = pred_data

        # Get individual model attributions
        attr_data = compute_individual_model_attributions(smiles, manager, code)
        attr_details[code] = attr_data

        # Get classification
        threshold = config.threshold
        classification = 'ACTIVE' if base_pred >= threshold else 'INACTIVE'

        # Compute mean attributions
        mean_scaffold_attr = float(np.mean([f['attribution'] for f in scaffold_data])) if scaffold_data else 0
        mean_substituent_attr = float(np.mean([f['attribution'] for f in substituent_data])) if substituent_data else 0

        # Store result
        results[code] = {
            'prediction': base_pred,
            'classification': classification,
            'threshold': threshold,
            'scaffold_data': scaffold_data,
            'substituent_data': substituent_data,
            'mean_scaffold_attr': mean_scaffold_attr,
            'mean_substituent_attr': mean_substituent_attr,
            'n_scaffolds': len(scaffold_data),
            'n_substituents': len(substituent_data),
            'agreement': agreement,
            'n_models': len(manager.loaded_managers.get(code, {}).get('models', [])),
            'pred_std': pred_data.get('ensemble_std', 0),
            'pred_min': pred_data.get('ensemble_min', base_pred),
            'pred_max': pred_data.get('ensemble_max', base_pred)
        }

    # Display prediction cards
    print("\n" + "="*70)
    print(" PREDICTION RESULTS (Full Attribution: Scaffolds + Substituents)")
    print("="*70)

    for code in valid_pathogens:
        if 'error' in results.get(code, {}):
            continue

        config = PATHOGEN_CONFIGS[code]
        result = results[code]

        html = create_prediction_card_v3(
            pathogen_name=config.name,
            pathogen_color=config.color,
            prediction=result['prediction'],
            threshold=result['threshold'],
            n_models=result['n_models'],
            classification=result['classification'],
            agreement=result['agreement'],
            mean_scaffold_attr=result['mean_scaffold_attr'],
            mean_substituent_attr=result['mean_substituent_attr'],
            n_scaffolds=result['n_scaffolds'],
            n_substituents=result['n_substituents'],
            pred_std=result['pred_std'],
            pred_min=result['pred_min'],
            pred_max=result['pred_max']
        )
        display(HTML(html))

    # Attribution visualizations
    if show_attributions:
        for code in valid_pathogens:
            if 'error' in results.get(code, {}):
                continue

            config = PATHOGEN_CONFIGS[code]
            result = results[code]

            print(f"\n" + "-"*70)
            print(f" Attribution Analysis: {config.name}")
            print("-"*70)

            visualize_molecule_attribution_v3(
                smiles,
                result['scaffold_data'],
                result['substituent_data'],
                result['prediction']
            )

    display_color_legend_v3()

    # Excel export
    if save_excel:
        print("\n" + "="*70)
        print(" EXPORTING RESULTS TO EXCEL")
        print("="*70)

        excel_path = export_results_to_excel_v3(
            smiles=smiles,
            results=results,
            pred_details=pred_details,
            attr_details=attr_details,
            output_dir=output_dir
        )

        results['exported_file'] = excel_path

    return results
