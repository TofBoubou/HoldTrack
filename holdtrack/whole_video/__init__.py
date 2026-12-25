"""Identity over the whole video.

The chain decides at each contact, with what surrounds the contact. The stages of this package
decide with the whole video in view: `pieces` cuts the identities where they may change person,
`portraits`, `cells`, `comparison` and `faces` say how much the pieces look alike, `successions`
which piece may follow which, and `search` gives each piece to a person. `contact` then decides
frame by frame inside the contacts, and `missed` and `unclaimed` write the persons who have no box.
`run` chains them, and `training` learns their models.
"""
