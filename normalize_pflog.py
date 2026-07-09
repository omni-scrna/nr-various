### Adapted from https://github.com/pachterlab/BHGP_2022  with the help of 
# claude.ai ###

# BSD 2-Clause License

# Copyright (c) 2022, Pachter Lab
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
from datetime import datetime
import h5py
import gzip
import numpy as np
from scipy import sparse
import anndata as ad
import scanpy as sc
from norm_sparse import norm_clr
from scclr_pflog import normalize_pflog

sys.path.insert(0, str(Path(__file__).parent / "src"))  # vendored `common` (src/common) + module-local writers
from common import cli  # noqa: E402
#from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402
#from phases import phase  # noqa: E402
#from obkit.logger import init_logger  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "src"))  # vendored `common` (src/common) + module-local writers
from common import cli  # noqa: E402
# from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402
# from phases import phase  # noqa: E402
# from obkit.logger import init_logger  # noqa: E402


# --- Normalization registry -------------------------------------------------
# To add a new flavor: write a function that takes an AnnData and returns an
# AnnData (with .X replaced), then register it here under a new key. No other
# code needs to change.

def _normalize_pflog(adata):
    print("computing PFlog with scclr target='auto'", flush=True)
    adata.X = normalize_pflog(sparse.csr_matrix(adata.X))
    return adata

def normalize_clr(adata, c=1.0):
    adata.X = norm_clr(sparse.csr_matrix(adata.X), c=c)
    return adata


NORMALIZATIONS = {
    #"PFlogScclr": _normalize_pflog,
    "PFlog": normalize_clr,
}


def parse_args():
    # We own the parser; src/common/cli injects the shared contract (base args + the
    # `NORM` stage I/O from common/schema). This module's method params are
    # hand-rolled below, so the whole CLI stays visible here.
    p = argparse.ArgumentParser(description="NORM module (PFlog)")
    cli.add_base_args(p)              # --output_dir, --name
    cli.add_stage_args(p, "NORM")     # --rawdata_h5ad, --filtered_cellids
    p.add_argument(
        "--flavor",
        type=str,
        required=True,
        choices=list(NORMALIZATIONS.keys()),
        help="Normalization type",
    )
    return p.parse_args()


def write_h5_matrix(x, output_file, feature_ids, cell_ids):
    """Write sparse matrix to H5."""
    x = sparse.csc_matrix(x)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    feature_ids = np.asarray(feature_ids, dtype=object)
    cell_ids = np.asarray(cell_ids, dtype=object)
    with h5py.File(output_file, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=x.data)
        g.create_dataset("indices", data=x.indices.astype(np.uint32))
        g.create_dataset("indptr", data=x.indptr.astype(np.uint32))
        g.create_dataset("shape", data=np.asarray(x.shape, dtype=np.uint32))
        g.create_dataset("genes", data=feature_ids, dtype=string_dtype)
        g.create_dataset("barcodes", data=cell_ids, dtype=string_dtype)
        features = g.create_group("features")
        features.create_dataset("id", data=feature_ids, dtype=string_dtype)
        features.create_dataset("name", data=feature_ids, dtype=string_dtype)
        features.create_dataset(
            "feature_type",
            data=np.asarray(["Gene Expression"] * len(feature_ids), dtype=object),
            dtype=string_dtype,
        )
        features.create_dataset(
            "genome",
            data=np.asarray([""] * len(feature_ids), dtype=object),
            dtype=string_dtype,
        )


def main():
    args = parse_args()

    # logging
    print(f"Output directory: {args.output_dir}")
    print(f"Module name: {args.name}")
    print(f"normalization method: {args.flavor}")
    print(f"rawdata.h5ad: {args.rawdata_h5ad}")
    print(f"filtered.cellids: {args.filtered_cellids}")

    # Read filtered cell IDs
    with gzip.open(args.filtered_cellids, "rt") as f:
        cellids = [line.strip() for line in f if line.strip()]
    print(f"  number of filtered cells: {len(cellids)}")

    adata = sc.read_h5ad(args.rawdata_h5ad)
    adata = adata[cellids, :].copy()
    adata.X = adata.layers["counts"].copy()
    print(f"  shape of adata.X: {adata.X.shape}")

    # Normalize
    adata = NORMALIZATIONS[args.flavor](adata)

    # transpose to features x cells
    d = adata.X.T
    feature_ids = list(adata.var_names)
    cell_ids = list(adata.obs_names)
    print(f"class(d): {type(d)}")
    print(f"dim(d): {d.shape}")

    # Write a simple output file
    output_file = args.output_dir / f"{args.name}_normalized.h5"
    print(f"output_file: {output_file}")
    write_h5_matrix(d, output_file, feature_ids=feature_ids, cell_ids=cell_ids)

    stat = output_file.stat()
    print(f"file size: {stat.st_size}")
    print(f"ctime: {datetime.fromtimestamp(stat.st_ctime)}")


if __name__ == "__main__":
    main()