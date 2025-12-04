# Introduction
The OthelloGPT-papers [Li et al., 2023](https://arxiv.org/abs/2210.13382) and [Nanda et al., 2023](https://arxiv.org/abs/2309.00941) are often mentioned as striking examples of Transformers learning an implicit *world model* through the next-token-prediction objective alone. OthelloGPT was trained to do next token prediction on sequences $\{x_t\}_{t=0}^{60}$ of move-indices $x_t \in \{0,63\}$. The Novel finding in the Othello papers is that the authors can extract the board-state from the hidden states of the trained model with high accuracy. 

The quick and dirty explanation for why this is an intresting finding goes something like this: 

"You often hear it said that LLMs are *stochastic parrots* that just repeat surface-level statistical patterns in the sequence that they are predicting. However, OthelloGPT seems to be an example of a model that learns to do next-token-prediction well by modelling how the board-state of the game evolves depending on the moves played. This is evidenced by the fact that we can extract a very precise board-state prediction from the hidden states of the model AND when we manipulate this predicted state from S to S' the model changes the next move predictions to match the moves that would be legal under the manipulated state S'."  

# Reimplementation of OthelloGPT
This notebook contains the code for my attempt at reproducing something like the results found in the OthelloGPT-papers [Li et al., 2023](https://arxiv.org/abs/2210.13382) and [Nanda et al., 2023](https://arxiv.org/abs/2309.00941). I did not want to fork any of the code since the model is quite simple – an 8 layer, 8 head and 512 embedding dim. GPT-style transformer based on [Kaparthy's minGPT](https://github.com/karpathy/minGPT) – so any mistakes are 100% mine. 

### Data Generation
The data used for training was generated using the ```gen_rnd_games.py``` which in turn uses the Othello game implementation found in ```othello.py```. There are no tests written for the functions in ```othello.py``` as correctness was easier to test by just playing the game using the ```play_othello.py``` script. The data is saved as ```.npy``` files for efficient storage and training. 

### Training Procedure
Instead of training my model on 20 million synthetic Othello games I trained until a top-1 validation-accuracy of $99.5\%$ was achieved ($\sim$ 2 million games). Note that in the papers the authors train until the model has an top-1 validation accuracy of $99.99\%$, but my compute budget is a little more limited :-). 

# Probing for the board-state
Now for the iterpretability (found in ```interp.ipynb```) – was I able to extract a world model from the hidden states using a simple linear probe? Well, compared to the mostly $>99\%$ accuracies reported in [Nanda et al., 2023](https://arxiv.org/abs/2309.00941), the yours/mine results are quite low. 


| Hidden State      | Black/White/Empty Accuracy | Yours/Mine/Empty Accuracy |
| :---------------- | :------------------------: | :------------------------: |
| HS 1.             | 0.776 | 0.871 |
| HS 2.             | 0.776 | 0.904 |
| HS 3.             | 0.779 | 0.933 |
| HS 4.             | 0.777 | 0.945 |
| HS 5.             | 0.776 | 0.955 |
| HS 6.             | 0.770 | 0.957 |
| HS 7.             | 0.761 | 0.947 |
| HS 8.             | 0.749 | 0.931 |

This result is somewhat intresting to me as it suggests that the more accurate board representation of OthelloGPT (the original, not mine) might only be learned *after* the Transformer can already predict the next move with high accuracy. This would be consistent with [recent findings](https://www.lesswrong.com/posts/gcpNuEZnxAPayaKBY/othellogpt-learned-a-bag-of-heuristics-1) which suggest that OthelloGPT may partially rely on simple heuristics for next-move prediction. It may be that the model slowly "groks" this intermediate board state representaion when training for very long on alot of games. 


# What we can learn from interpretability work on OthelloGPT
I think that the work of [Li et al., 2023](https://arxiv.org/abs/2210.13382) and [Nanda et al., 2023](https://arxiv.org/abs/2309.00941) argues pretty convincingly that OthelloGPT learns to track the board-state given an input sequence, but I do not think that this board-state is updated by a process that looks something like "sequentially apply an approximate version of the Othello transistion-function 60 times". So if we by *a world model* mean something like "compressed representation of world states and their transistion-function" (perhaps most prominently argued in [Richens et at., 2025](https://arxiv.org/pdf/2506.01622)), then the OthelloGPT paper does not really adress the transistion-funciton part. 

### Sequentiality 
The *statelessness* of the Transformer is a key limitation here. Consider for a moment how an RNN could solve next-token-prediction of Othello move sequences. At time-step $t=0$ the RNN might memorize the starting-board $B_0$ and use that to predict the legal moves. Then at $t=1$ the RNN takes $B_0$ as a hidden state and updates to the board-prediction $B_1$ in accordance with the transistion-function of Othello and move $x_1$ and so on. 

Transformers like OthelloGPT cannot access it's own previous representations in quite the same way. For example, if in layer $\ell$ a model has computed a final board-state $B_t$ at time $t$, then at time $t+1$ the model can only access $B_t$ in layer $\ell+1$. This limitation bounds how many truly sequential board-updates the transformer can implement. Instead the model is forced to compute sequences of moves in a much more concurrent manner.  

### A bag of heuristics?
Now, it may be that OthelloGPT *is* actually simulating the transistion-function for different time-steps largely in parallel, but might also generate the predicted board-state using a large battery of heuristics that incrementially "upweighs" the likelihood of the most recent board-state. However, as pointed out by a commenter in [a report](https://www.lesswrong.com/posts/gcpNuEZnxAPayaKBY/othellogpt-learned-a-bag-of-heuristics-1) suggesting that OthelloGPT may employ simple heuristics to generate the board-state, it is really hard to distinguish a bag of heuristics and a coherent algorithm made out of simple operations. 

![](circuit_complexity.png)

I do not know any method of gauging whether or not any collection of simple heuristics secretly corresponds to a simple recurrent algorithm. To my eye at least, it seems truly difficult to split this particular hair. 


# Some Experiments

### Looking for grid-structure in the token embeddings
On the back of [my finding](https://github.com/PeterBjerreHansen/Reverse-engineering-a-transformer-for-5-digit-addition) that a Transformer trained on 5-digit addition learned 1d scalar embeddings for the digits 0–9 (the digit-embeddings lie on a line with constant and increasing spacing from 0 to 9), I expected OthelloGPT to have learned token-embeddings with (among other features like "corner square") a 2D grid "subspace" where the board-coordinates where linearly encoded. So, I spent alot of time trying to analyse the token-embeddings with little to show for it. 

The problem with this line of thinking is that the model needs to represent information about multiple squares in one hidden state by linearly combining their value vectors. For the model to be able to cleanly express features like “square s is mine/yours/empty” via a linear readout from any such combined representation, it is much more preferable if each square is associated with (approximately) its own feature direction, rather than all squares sharing a low-dimensional grid subspace. A more factored representation makes square-level features more linearly separable even after superposition, whereas a 2D grid encoding would entangle the squares in a way that complicates linear readout.

More generally, I see this as an example of [The Linear Representation Hypothesis](https://arxiv.org/abs/2311.03658) – namely that useful concepts (like coordinate and color-information for OthelloGPT) tend to be represented linearly as some direction in Transformer models' embeddings. 

### Attention Patterns 
Looking at the attention-patterns of my OthelloGPT (see ```interp.ipynb```), we are able to pretty much rule out one prima facie plausible explanation for how the transformer is able to track the board state. Since the transformer has to infer the board-state in a just few sequential updates between layers, one could imagine that the transformer would chunck the input sequence such that the first couple of layers attend mostly to early moves in order to infer an intermediate (early) board-state which is then picked up and updated by later layers attending mostly to later moves. 

However, we do not see this time-dependent attention pattern. Instead we see that the first layer attends (on average) almost uniformly to all time-steps, and layers 2 through 8 attend (on average) almost exclusively the most recent moves. Likewise we do not see particular layer-wise specialization on specific parts of the board. This is not to say that there are not time or place sensitive attention-heads! Just that we see no layer-wise specialization for specific time-steps or areas of the grid (which could allow chuncked sequential board-updates). 

### Probing for move-information 
Just like we can probe for the yours/mine/empty bord-state, we can simplify and simply probe for occupancy and achieve an accuracy >99% from the very first layer (but lower in the last layers as board-state info is flushed out in favor of legality-info). We can define other probes for "who played what when?"-types of information to see if the model uses any specific combination for creating the board state prediction. However, when we probe combinations like (move, player) and (move, time) the accuracy is much lower, which suggests that the model is doing something that does not look like (1) craft a hidden state of when what moves where played and by who, (2) update the hidden state to infer the board state. However, just because the information is not jammed into one hidden state, this does not imply that the model is not using the "who played what when?" information.
