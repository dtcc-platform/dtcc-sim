"""Pure parameter and sparse-QP imports must not require the FEniCSx runtime."""
import subprocess
import sys
import textwrap
import pytest


def test_sparse_qp_and_parameters_import_without_fenics():
    pytest.importorskip("scipy")
    code = textwrap.dedent("""
        import sys
        class NoFenics:
            def find_spec(self, name, path=None, target=None):
                if name == "dolfinx" or name.startswith("dolfinx."):
                    raise ModuleNotFoundError("FEniCSx intentionally unavailable", name="dolfinx")
                return None
        sys.meta_path.insert(0, NoFenics())
        import numpy as np
        from scipy import sparse
        from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionParameters, TransportBoundary
        from dtcc_sim.advection_diffusion._bounded_qp import solve_qp
        assert BoundedAdvectionDiffusionParameters().lower_bound == 0.
        TransportBoundary("closed", tags=1)
        x, _, report = solve_qp(sparse.eye(3, format="csr"), np.array([-1.,3.,0.]),
            sparse.csr_matrix([[1.,1.,1.]]), np.array([1.]),
            np.array([0.,-np.inf,-np.inf]), np.array([np.inf,1.,np.inf]))
        np.testing.assert_allclose(x,[0.,1.,0.],atol=1e-12)
        assert report["algebraic_converged"]
        assert not any(n == "dolfinx" or n.startswith("dolfinx.") for n in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
