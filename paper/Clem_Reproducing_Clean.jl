#imports
using Revise
using Usadel
using Plots
using LaTeXStrings



#Running the Clem junctions:

#setting base parameters for solver (copied)
N_grid = 16
N_energy = 6
pJFNK = JFNKParameters(15, 200)
pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac);
bulkSolver = SolverParameters(4, N_energy, pJFNK, :ultraspherical, :monienfrac); #smaller Ngrid for speed





qlist = collect(range(0.0, 1.0, 301))
tlist = collect(range(0.01, 0.99, 25))
Tc = 11.9
s0 = Material(3e28, 1.45e-6, 22.5e-9, Tc)


# define layers relative to base material. xi = 7.7 nm. 
s1_layer = Material(s0.n, s0.rho, 2*s0.xi, s0.Tc)

j0 = 1.491 * s1_layer.N0 * 1.602e-19 * (2.1 * 1.38e-23 * s1_layer.Tc)^(1.5)*(s1_layer.D/(1.055e-34))^(0.5)
#println(j0) #for reference and checking

s2_layer = Material(s0.n, 1e6 * s0.rho, 5e-6 * s0.xi, 0.0*s0.Tc) 
s3_layer = Material(s0.n, s0.rho, 2 * s0.xi, s0.Tc)

# boundary parameters
gamma = [0.1, 0.1]
Z = [1e6, 1e6]

#creating stackups for the current
pStackup = StackupParameters([s1_layer, s2_layer, s3_layer], gamma, Z, :normal);
bulkStackup = StackupParameters(s1_layer, :normal);

#Doing a loop over all the temperatures. Required since we're running the solver until it fails to converge.
ti = 1
#spaces for solns
uhat = zeros(640, length(tlist), length(qlist))
j = zeros(length(qlist), length(tlist))
p_jq = plot()
while ti <= size(tlist, 1)
    T = tlist[ti]

    #actual solve step
    u_partial, qtilde, converged, q_steps, gcr_iter, newton_err =
        solve_usadel_matsubara([T], qlist, 10, pSolver, pStackup, false, allow_unconverged=true;);
    
    #assignment plus plotting
    uhat[:, ti, :] = u_partial
    j[:, ti] = Usadel.calculate_current(u_partial, [T], qlist, pSolver, pStackup)
    plot_jq!(p_jq, u_partial, [T], qlist, pSolver, pStackup)
    global ti += 1
end

#creating a plot of j/j0 vs. q
display(p_jq)


#Generate the bulk current using the bulkStackup.
u_bulk, qtilde_bulk, converged, q_steps, gcr_iter, newton_err = 
    solve_usadel_matsubara(tlist, qlist, 10, bulkSolver, bulkStackup, true, allow_unconverged=true;);
j_bulk = Usadel.calculate_current(u_bulk, tlist, qlist, bulkSolver, bulkStackup)



#Assigning zero lists for data processing.
jc_list = zeros(size(tlist))
bardeen_j = zeros(101)
ab_j = zeros(101)
i = 1
bulk_jcs = zeros(size(tlist))
j_norm = maximum(j[:,1])
bulk_j_norm = maximum(j_bulk[:,1])

#println(j_norm*j0)

#creating the plot of bardeen and regular ambegaokar-baratoff dependence
while i <= size(tlist, 1)
    T = tlist[i]
    jc_list[i] = (maximum(j[:,i])/(j_norm))^(2/3)
    bulk_jcs[i] = (maximum(j_bulk[:,i])/(bulk_j_norm))^(2/3)
    global i += 1
end

jc_list[1] = 1
bulk_jcs[1] = 1

#extracted from Clem paper's plot
clem_T = [0.12446351931330471, 0.1313304721030043, 0.17682403433476396, 0.18798283261802576, 0.24120171673819746, 0.2978540772532189, 0.3133047210300429, 0.32789699570815456, 0.3373390557939915, 0.3493562231759657, 0.3570815450643777, 0.3716738197424893, 0.3991416309012876, 0.4266094420600859, 0.4412017167381975, 0.4763948497854078, 0.4909871244635194, 0.5304721030042919, 0.5682403433476395, 0.6257510729613736, 0.6618025751072962, 0.6892703862660945, 0.7030042918454937, 0.7630901287553649, 0.8, 0.8223175965665237, 0.8386266094420602, 0.8609442060085839, 0.8832618025751073, 0.9012875536480689, 0.9184549356223177, 0.9356223175965668, 0.945922746781116, 0.9570815450643779, 0.9682403433476396, 0.9776824034334766, 0.9845493562231762, 0.9905579399141633, 1.0000000000000002, 1.001716738197425]
clem_j = [0.9957983193277311, 0.9873949579831933, 0.9831932773109244, 0.9823529411764707, 0.9764705882352942, 0.9764705882352942, 0.9722689075630252, 0.9689075630252101, 0.9663865546218487, 0.9638655462184874, 0.9554621848739496, 0.9495798319327732, 0.9361344537815126, 0.9302521008403362, 0.9109243697478991, 0.8966386554621849, 0.8823529411764706, 0.8428571428571429, 0.8134453781512605, 0.7554621848739496, 0.6966386554621848, 0.6621848739495798, 0.6327731092436975, 0.5310924369747899, 0.45882352941176474, 0.41008403361344536, 0.37899159663865545, 0.33613445378151263, 0.28991596638655465, 0.24537815126050422, 0.2092436974789916, 0.16050420168067228, 0.13949579831932774, 0.10588235294117648, 0.07899159663865546, 0.0546218487394958, 0.04201680672268908, 0.023529411764705882, 0.015966386554621848, 0.0042016806722689065]

clemplot = plot(legendfont=font(6, "Computer Modern"), xlabel = L"T/T_c", ylabel = L"\left[j_d(T)/j_d(0)\right]^{2/3}", xtickfont=font(6,"Computer Modern"), ytickfont=font(6,"Computer Modern"), xguidefont = font(6,"Computer Modern"), yguidefont = font(6,"Computer Modern"))
colors = (palette(:Oranges), palette(:Blues), palette(:Purples))
plot!(tlist, bulk_jcs, shape=[:rect], seriestype=:scatter, label = "Bulk Value", color = colors[2][4])
plot!(clem_T, clem_j, shape=[:utriangle], seriestype=:scatter, label = "Clem Data", color = :black)
plot!(tlist, jc_list, shape=[:circle], seriestype=:scatter, ylims=[0, 1.1], xlims=[0,1.1], label = "Solver SIS", color = colors[2][end - 2])

dense_T = range(start = 0, step = 0.01, length = 101)
#println(dense_T)
for i in range(start = 1, length = 101)
    T = dense_T[i]
    bardeen_j[i] = 1 - (T)^2
    gap = tanh(2.1 * (1/T - 1)^(0.5))
    ab_j[i] = (gap * tanh(2.1 * gap/(2 * T)))^(2/3)
end
#println(bardeen_j)
plot!(dense_T, bardeen_j, label = "Bardeen", color = colors[1][end-2])
plot!(dense_T, ab_j, label = "Ambegaokar-Baratoff", color = colors[1][5], linestyle=:dash)

# println(jc_list)
# println(tlist)
display(clemplot)

#savefig(clemplot, "images/clem_reproduction.pdf")








