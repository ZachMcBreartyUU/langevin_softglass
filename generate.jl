import DifferentialEquations
import StochasticDiffEq as SDE
import Plots
import HDF5

# println(PROGRAM_FILE)
# for x in ARGS
#     println(x)
# end

path = ARGS[1]
mkpath(path)

N = parse(Int64, ARGS[2]) # Int(1e6)
dt = parse(Float64, ARGS[3])# 1e-3
R = parse(Float64, ARGS[4])
m = parse(Float64, ARGS[5])
ep0 = parse(Float64, ARGS[6])
ep1 = parse(Float64, ARGS[7])

function A(x, p, t)
    -R*x + m*x^3 - x^3*abs(x)
end
B(x, p, t) = sqrt(ep0 + ep1 * x^2)

tspan = (0.0, N*dt)
prob = SDE.SDEProblem(A, B, 0.0, tspan)
# println(prob)
sol = SDE.solve(prob, SDE.EM(), dt=dt)

HDF5.h5open(path * "/run.h5", "w") do file
    write(file, "x", sol[:])
end

# Plots.plot(sol.t, sol.u)