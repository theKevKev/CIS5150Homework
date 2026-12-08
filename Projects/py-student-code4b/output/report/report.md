# Questions

What do you observe when you run hard SVM on the data set (u3, v3)? Write your
answer in the report. Also try running these programs with several different random seeds
and report the results. Try varying rho - what behavior do you notice? Are there choices of
ρ where the program breaks?

# Answers

1. Test set (u3, v3): Hard SVM fails to converge, because the data is not linearly separable.
2. Random Seed edits: Basically doesn't change the lines found, there are slight alterations but mostly the same. Sometimes, the change in seed can result in the data not being linearly separable, but given they come from roughly a similar distribution, this doesn't happen a lot.
3. Varying rho (I ranged between 1 and 200) doesn't change the results pretty much, unless I choose a rho that is _very big_, for example, when doing rho = 50_000, the model "did not converge" despite the data being linearly separable. It did affect the convergence speed though, with rho = 10 being the most efficient.
