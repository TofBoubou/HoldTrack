"""HoldTrack on SportsMOT: team sports, a moving camera, players who leave the image and return.

`detector` reads the images with the public YOLOX-X of the benchmark. `motion` follows the
background, and `pieces` links the detections into short tracks that hold one player each. `links`
says which piece may follow which, with the help of the four trackers of `trackers`, and `portraits`
which pieces look alike. `identities` then gives each piece to a player over the whole video, with
the search of `holdtrack.whole_video`. `finishing` removes the persons who do not play and fills
short gaps, and `boxes` decides the extent of each box. `run` chains the steps, `training` learns
the decisions, and `network_training` the three networks of `networks`.
"""
