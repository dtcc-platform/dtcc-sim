"""Independent SI emission-kernel integrals and inventory validation."""
from copy import deepcopy
import json
import math
import numpy as np
import pytest
from scipy.integrate import quad
from dtcc_sim.advection_diffusion.emissions import EmissionInventory


def inventory():
    return dict(type="FeatureCollection",coordinate_crs="EPSG:3006",pollutant="NOx",
        metadata=dict(reference="constructed test input",license="CC0",period="steady scenario",status="scenario"),
        features=[
            dict(type="Feature",id="stack",geometry=dict(type="Point",coordinates=[0.,0.,0.]),
                 properties=dict(sigma_m=.3,rate=.002,unit="kg/s")),
            dict(type="Feature",id="road",geometry=dict(type="LineString",coordinates=[[0.,0.,0.],[2.,0.,0.]]),
                 properties=dict(sigma_m=.2,rate=.001,unit="kg/(m s)")),
        ])


def load(tmp_path,data):
    path=tmp_path/"emissions.json";path.write_text(json.dumps(data))
    return EmissionInventory(path,crs=data["coordinate_crs"])


def test_point_kernel_integral_and_peak(tmp_path):
    data=inventory();data["features"]=data["features"][:1]
    s=load(tmp_path,data)
    assert s(np.zeros((3,1)))[0]==pytest.approx(.002/(math.pi**1.5*.3**3))
    x_integral=quad(lambda x: float(s(np.array([[x],[0.],[0.]]))[0]),-3,3,epsabs=1e-13)[0]
    # Independently integrate x and analytically integrate the y,z factors.
    assert x_integral*math.pi*.3**2==pytest.approx(.002,abs=1e-13)
    assert s.report["full_space_emission_kg_s"]==.002


def test_rotated_line_matches_independent_point_kernel_integration(tmp_path):
    data=inventory();data["features"]=data["features"][1:]
    a=np.array([1.,-2.,.5]);b=np.array([2.,-.5,1.])
    data["features"][0]["geometry"]["coordinates"]=[a.tolist(),b.tolist()]
    s=load(tmp_path,data)
    length=np.linalg.norm(b-a);unit=(b-a)/length
    points=np.random.default_rng(8).normal(size=(3,15))*.4+(a+b)[:,None]/2
    actual=s(points)
    expected=[]
    for point in points.T:
        expected.append(quad(lambda t: .001/(math.pi**1.5*.2**3)*np.exp(-np.sum((point-a-t*unit)**2)/.2**2),
                             0,length,epsabs=1e-14,epsrel=1e-12)[0])
    np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=1e-10)
    assert s.report["full_space_emission_kg_s"]==pytest.approx(length*.001)


def test_line_total_integral_and_superposition(tmp_path):
    data=inventory()
    both=load(tmp_path,data)
    line_data=deepcopy(data);line_data["features"]=line_data["features"][1:]
    line=load(tmp_path,line_data)
    x_integral=quad(lambda x: float(line(np.array([[x],[0.],[0.]]))[0]),-3,5,epsabs=1e-13)[0]
    assert x_integral*math.pi*.2**2==pytest.approx(.002,abs=1e-13)
    point_data=deepcopy(data);point_data["features"]=point_data["features"][:1]
    point=load(tmp_path,point_data)
    points=np.random.default_rng(7).normal(size=(3,20))
    np.testing.assert_allclose(both(points),line(points)+point(points),atol=1e-15)
    assert both.report["full_space_emission_kg_s"]==pytest.approx(.004)
    assert both(np.array([[20.],[0.],[0.]]))[0]>=0


@pytest.mark.parametrize("problem",["unit","crs","missing_z","negative","duplicate","missing_metadata","mixed_pollutant","degenerate","geographic"])
def test_invalid_inventory(tmp_path,problem):
    d=inventory()
    if problem=="unit":d["features"][0]["properties"]["unit"]="kg/year"
    if problem=="crs":d["coordinate_crs"]="EPSG:4326"
    if problem=="missing_z":d["features"][0]["geometry"]["coordinates"]=[0,0]
    if problem=="negative":d["features"][0]["properties"]["rate"]=-1.
    if problem=="duplicate":d["features"][1]["id"]="stack"
    if problem=="missing_metadata":del d["metadata"]["reference"]
    if problem=="mixed_pollutant":d["features"][0]["properties"]["pollutant"]="PM10"
    if problem=="degenerate":d["features"][1]["geometry"]["coordinates"]=[[0,0,0],[0,0,0]]
    if problem=="geographic":d["coordinate_crs"]="EPSG:4326"
    p=tmp_path/"bad.json";p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        EmissionInventory(p,crs=d["coordinate_crs"] if problem=="geographic" else "EPSG:3006")


def test_nonfinite_json_rejected(tmp_path):
    d=inventory();d["features"][0]["properties"]["rate"]=float("nan")
    with pytest.raises(ValueError,match="Nonfinite"):
        load(tmp_path,d)


@pytest.mark.simulation
@pytest.mark.parametrize("direction", ["axis", "rotated"])
def test_road_feature_normalization_is_segmentation_invariant(tmp_path, direction):
    pytest.importorskip("basix")
    from dtcc_core import BoxMesh

    d = inventory()
    d["features"] = d["features"][1:]
    a = np.array([.05, .2, .3])
    b = np.array([.95, .2, .3]) if direction == "axis" else np.array([.9, .8, .7])
    d["features"][0]["properties"]["sigma_m"] = .3
    d["features"][0]["geometry"]["coordinates"] = [a.tolist(), b.tolist()]
    first = load(tmp_path, d)
    split = deepcopy(d)
    split["features"][0]["geometry"]["coordinates"] = [
        a.tolist(), (a+.23*(b-a)).tolist(), b.tolist()]
    second = load(tmp_path, split)
    domain = BoxMesh(6, 4, 4)
    for source in (first, second):
        source.normalize_on_mesh(domain)
    t = np.linspace(0, 1, 61)
    samples = a[:, None]+(b-a)[:, None]*t
    np.testing.assert_allclose(first(samples), second(samples), rtol=1e-11, atol=1e-14)
    # Independent tensor-product cubature over the unit cube.
    g, w = np.polynomial.legendre.leggauss(24)
    xyz = np.array(np.meshgrid(*([.5*(g+1)]*3), indexing="ij")).reshape(3, -1)
    weights = np.einsum("i,j,k->ijk", .5*w, .5*w, .5*w).ravel()
    target = .001*np.linalg.norm(b-a)
    for source in (first, second):
        assert weights@source(xyz) == pytest.approx(target, rel=1e-8)
        assert len(source.report["normalization_factors"]) == 1


@pytest.mark.simulation
def test_normalization_keeps_gaussian_tail_when_release_is_outside_support():
    pytest.importorskip("basix")
    from dtcc_core import BoxMesh

    data = inventory()
    data["features"] = data["features"][:1]
    feature = data["features"][0]
    feature["geometry"]["coordinates"] = [-.9, .15, .15]
    feature["properties"]["sigma_m"] = .1
    mesh = BoxMesh(3, 3, 3)
    mesh.vertices[:] *= [.06, .3, .3]
    source = EmissionInventory(data, crs="EPSG:3006")

    source.normalize_on_mesh(mesh)

    fraction = .5 * (math.erfc(9.) - math.erfc(9.6)) * math.erf(1.5)**2
    assert source.report["full_tail_feature_ids"] == ["stack"]
    assert source.scales[0] == pytest.approx(1. / fraction, rel=1e-8)
    assert source(np.array([[.02], [.15], [.15]]))[0] > 0.


def test_local_metric_inline_and_file_inputs_match(tmp_path):
    from dtcc_sim.advection_diffusion import load_emissions
    data = inventory()
    data["coordinate_crs"] = None
    local = load(tmp_path, data)
    inline = EmissionInventory(load_emissions(tmp_path/"emissions.json"), crs=None)
    points = np.random.default_rng(42).normal(size=(3, 17))
    np.testing.assert_array_equal(local(points), inline(points))
    assert local.report["input_kind"] == "local_file"
    assert inline.report["input_kind"] == "inline_geojson"
    assert inline.report["path"] is None


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263"])
def test_inline_inventory_rejects_nonmetric_crs(crs):
    data = inventory()
    data["coordinate_crs"] = crs
    with pytest.raises(ValueError, match="projected.*metre"):
        EmissionInventory(data, crs=crs)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_load_emissions_rejects_nonfinite_json(tmp_path, number):
    from dtcc_sim.advection_diffusion import load_emissions
    path = tmp_path/"bad.json"
    path.write_text('{"value": '+number+'}')
    with pytest.raises(ValueError, match="Nonfinite"):
        load_emissions(path)


@pytest.mark.simulation
def test_unresolved_point_normalization_rejects_nonfinite_factor():
    pytest.importorskip("basix")
    from dtcc_core import BoxMesh

    data = inventory()
    data["features"] = data["features"][:1]
    feature = data["features"][0]
    feature["geometry"]["coordinates"] = [
        .592169227782303, .8211743527249135, .13809495219337373]
    feature["properties"]["sigma_m"] = .00011893639003967895
    source = EmissionInventory(data, crs="EPSG:3006")
    # This release is inside the unit cube but far narrower than its cells.
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="unresolved"):
            source.normalize_on_mesh(BoxMesh(1, 1, 1))
    np.testing.assert_array_equal(source.scales, [1.])
    assert "normalization_factors" not in source.report


def test_inventory_rejects_overflowing_declared_total():
    data = inventory()
    point = data["features"][0]
    point["properties"]["rate"] = 1.e308
    second = deepcopy(point)
    second["id"] = "second-stack"
    data["features"] = [point, second]
    with pytest.raises(ValueError, match="finite"):
        EmissionInventory(data, crs="EPSG:3006")


def test_inventory_rejects_overflowing_road_length():
    data = inventory()
    data["features"] = data["features"][1:]
    data["features"][0]["geometry"]["coordinates"] = [[-1.e200, 0., 0.], [1.e200, 0., 0.]]
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="finite"):
            EmissionInventory(data, crs="EPSG:3006")
