clear all
set more off
args path h receipt method ado
import delimited using "`path'", clear asdouble
if "`method'" == "rdrobust" {
    adopath ++ "`ado'"
    mata: mata mlib index
    timer on 1
    quietly rdrobust y x, h(`h') b(`h') vce(hc0)
    scalar jump = e(tau_cl)
    scalar stderr = e(se_tau_cl)
    scalar active = e(N_h_l) + e(N_h_r)
    timer off 1
}
else {
    timer on 1
    generate double u = x / `h'
    generate double w = 1 - abs(u)
    generate byte d = x >= 0
    generate double du = d * u
    quietly regress y d u du [aw=w] if w > 0, vce(robust)
    scalar jump = _b[d]
    scalar stderr = _se[d] * sqrt((e(N)-e(rank))/e(N))
    scalar active = e(N)
    timer off 1
}
quietly timer list 1
scalar elapsed = 1000*r(t1)
file open out using "`receipt'", write replace
file write out %24.17g (elapsed) " " %24.17g (jump) " " %24.17g (stderr) " " %12.0f (active) " " (c(stata_version)) " " (c(SE)) _n
file close out
