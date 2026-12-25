"""The two stages over the whole video, as they run on MOT17.

`persons` decides the identity of each track again over the whole video: `doubts` finds where a
track may change person, and `pieces` compares the pieces between the doubts. `candidates` proposes
boxes for the persons who have none in a frame, and `values` says what each of them would bring.
`run` chains the stages, and `training` learns their trees.
"""
