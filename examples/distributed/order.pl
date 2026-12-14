% Proposed event positions for exchange(early_wait=True), in source order.
:- use_module(library(clpfd)).

proposal(Positions, Changes) :-
    Positions = [S0,W0,R0,D0,S1,W1,R1,D1],
    Positions ins 1..8,
    all_distinct(Positions),
    % Start with the send and finish with the receive wait on each rank.
    S0 #< W0, S0 #< R0, W0 #< D0, R0 #< D0,
    S1 #< W1, S1 #< R1, W1 #< D1, R1 #< D1,
    % Both posts must precede either completion of a pair.
    R1 #< W0, S0 #< D1,
    R0 #< W1, S1 #< D0,
    % Count ranks where we moved the receive ahead of the send wait.
    A #<==> (R0 #< W0),
    B #<==> (R1 #< W1),
    Changes #= A + B,
    labeling([min(Changes)], Positions).

main :- once(proposal(Positions, _)), writeln(Positions).
