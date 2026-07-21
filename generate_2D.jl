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
dt = parse(Float32, ARGS[3]) # 1e-3
R = parse(Float32, ARGS[4])
ep0 = parse(Float32, ARGS[5])
ep1 = parse(Float32, ARGS[6])
tau = parse(Float32, ARGS[7])
U = parse(Float32, ARGS[8])
lb = parse(Float32, ARGS[9])

function m(s)
    if s > 1
        return (s - 1) / sqrt(s)
    else
        return 0.0
    end
end

function A(x, p, t)
    phi = x[1]
    sigma = x[2]
    [
        -R*phi + m(sigma)*phi^3 - phi^3*abs(phi),
        (U - phi^2 * sigma - lb * (m(sigma)^2 - phi^2)*sigma) / tau
    ]
end
B(x, p, t) = [sqrt(ep0 + ep1 * x[1]^2), 0.0]

tspan = (0.0, N*dt)
prob = SDE.SDEProblem(A, B, [0.0, 1.0], tspan)
# println(prob)
sol = SDE.solve(prob, SDE.EM(), dt=dt)

HDF5.h5open(path * "/run.h5", "w") do file
    write(file, "phi", sol[1, :])
    write(file, "sigma", sol[2, :])
end