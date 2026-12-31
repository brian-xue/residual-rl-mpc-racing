import cython

ctypedef double[::1] Vector
ctypedef double[:, ::1] Matrix
ctypedef double[:, :, ::1] Tensor

@cython.locals(N=Py_ssize_t, k=Py_ssize_t, i=Py_ssize_t, j=Py_ssize_t, n=Py_ssize_t,
               qy=double, qp=double, qv=double, qa=double, r0=double, r1=double, qT=double,
               s_max=double, a_max=double, du_max=double, da_max=double, lf=double, lr=double,
               front=double, rear=double, v_min=double, s=double, a=double, b=double,
               c=double, d=double, det=double, i00=double, i01=double, i11=double,
               total=double, dynamics=double, margin=double, cf=double, cr=double,
               af=double, ar=double, square=double, e=double, course=double,
               v=Vector, t=Vector, m=Vector, before=Vector, now=Vector, at=Vector,
               V=Matrix, T=Matrix, W=Matrix, kk=Matrix, L=Matrix, P=Matrix, G=Matrix,
               Kx=Tensor, Kd=Tensor)
cpdef int attempt(Vector z0, Tensor Phi, Tensor Gam, Matrix w, Vector v_ref,
                  Vector a_ref, Vector vb, Vector rb, Vector a_up, Vector par,
                  Vector tol, Matrix z, Matrix u, Matrix y, Vector about)
