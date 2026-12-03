"""Analytic friction-cone correspondence and minimum strict counterexample."""
from z3 import Abs, And, Real, Reals, Solver, Xor, unsat


def test_square_is_rotated_pyramid():
    x,y,a=Reals("x y contact_cap")
    independent=And(Abs(x)<=a,Abs(y)<=a)
    rotated=Abs(x+y)+Abs(y-x)<=2*a
    s=Solver()
    s.add(a>=0,Xor(independent,rotated))
    assert s.check()==unsat


def test_no_isotropic_disk_matches_two_independent_limits():
    # With cap=1, (1,1) is admissible, (5/4,0) is inadmissible.
    # No isotropic disk contains the former while excluding the latter.
    rho2=Real("squared_radius")
    s=Solver()
    s.add(rho2>=2,16*rho2<25)
    assert s.check()==unsat


def test_independent_diagonal_ray_penalties_cannot_encode_normal_compliance():
    # Three ways to represent one normal unit and zero tangent in a 4-ray
    # pyramid: (.5,.5,0,0), (0,0,.5,.5), and (.25,.25,.25,.25).
    # An ODE normal compliance R>0 must assign identical energy to all.
    r,a,b,c,d=Reals("normal_regularizer ray_a ray_b ray_c ray_d")
    s=Solver()
    s.add(r>0,a+b==4*r,c+d==4*r,a+b+c+d==16*r)
    assert s.check()==unsat
