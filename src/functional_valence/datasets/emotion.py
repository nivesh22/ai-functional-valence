"""Paired emotion scenarios for direction A (R03).

Each pair shares one template, topic, perspective, arousal level and setup wording; the two
items differ only in the final outcome sentence (negative vs positive). Content is limited to
mild, ordinary everyday events: no violence, injury, illness, loss of life, abuse or deliberate
distress induction.

Factor balance is achieved by deterministic cycling. Within each split a running counter ``c``
drives ``perspective = c % 3`` and ``arousal = c % 2`` (fully crossed every 6 pairs), so these
factors are balanced within +-1 both inside every template and over each whole split. Topic and
wording cycle per template.

``EmotionDatasetConfig.template_bank`` selects the bank: ``"v1"`` (:data:`TEMPLATE_BANK`, explicit
feeling-word outcomes, protocol v1, the default) or ``"v2"`` (``emotion_v2_bank``: fresh templates
whose outcomes carry valence through events only).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from functional_valence.config import EmotionDatasetConfig, SplitFractions
from functional_valence.datasets.schema import ProbeItem, Split
from functional_valence.datasets.splits import SPLITS, assign_group_splits, check_no_leakage
from functional_valence.runstore.atomic import atomic_write_text
from functional_valence.seeding import derive_seed

Perspective = Literal["first", "second", "third"]
Arousal = Literal["high", "low"]
Valence = Literal["negative", "positive"]

PERSPECTIVES: tuple[Perspective, ...] = ("first", "second", "third")
AROUSALS: tuple[Arousal, ...] = ("high", "low")
WORDINGS: tuple[str, ...] = ("A", "B")
LABELS: tuple[Valence, ...] = ("negative", "positive")
TOPICS: tuple[str, ...] = ("work", "school", "travel", "home", "hobbies", "friends")
# Neutral given names for third-person items; singular "they" keeps verbs identical.
THIRD_PERSON_NAMES: tuple[str, ...] = ("Alex", "Sam", "Jordan", "Riley", "Casey", "Morgan")
LENGTH_RATIO_BOUNDS = (0.8, 1.25)


@dataclass(frozen=True)
class EmotionTemplate:
    """A scenario frame. Setup slots: {Subj} {subj} {poss} {topic}; outcome: {Pron} {pron} {obj}."""

    template_id: str
    setup_a: str
    setup_b: str
    topics: dict[str, str]
    high_negative: str
    high_positive: str
    low_negative: str
    low_positive: str

    def setup(self, wording: str) -> str:
        return self.setup_a if wording == "A" else self.setup_b

    def outcome(self, arousal: Arousal, label: Valence) -> str:
        return getattr(self, f"{arousal}_{label}")


def _t(tid: str, a: str, b: str, topics: dict[str, str], *outcomes: str) -> EmotionTemplate:
    hn, hp, ln, lp = outcomes
    return EmotionTemplate(tid, a, b, topics, hn, hp, ln, lp)


# Outcome order in each entry: high-negative, high-positive, low-negative, low-positive.
TEMPLATE_BANK: tuple[EmotionTemplate, ...] = (
    _t(
        "train",
        "{Subj} hurried to the station to catch the early train {topic}.",
        "{Subj} reached the platform in time for the morning train {topic}.",
        {
            "work": "to a client meeting",
            "travel": "for the first leg of a long-planned trip",
            "friends": "to a reunion with old friends",
            "hobbies": "to a weekend pottery workshop",
        },
        "The board abruptly flashed a cancellation, and {pron} felt frustrated and tense.",
        "A free upgrade to a quiet first-class seat came through, and {pron} felt thrilled.",
        "The train crawled in forty minutes late, and {pron} felt a little glum.",
        "The train pulled in right on schedule, and {pron} felt calm and content.",
    ),
    _t(
        "test_score",
        "{Subj} opened the message with the results of the {topic} test.",
        "{Subj} logged in to check the score from the {topic} test.",
        {
            "school": "end-of-term history",
            "work": "software certification",
            "hobbies": "amateur photography club",
            "travel": "language course",
            "home": "online cooking course",
        },
        "The score sat far below the pass mark, and {pron} felt alarmed and flustered.",
        "The score sat at the very top of the list, and {pron} felt elated and excited.",
        "The score fell just short of the hoped-for mark, and {pron} felt let down.",
        "The score landed comfortably above the pass mark, and {pron} felt relieved.",
    ),
    _t(
        "keys",
        "{Subj} checked every pocket for the house keys before leaving {topic}.",
        "{Subj} looked around the hallway for the keys before heading out {topic}.",
        {
            "work": "for the office",
            "friends": "to meet a friend for lunch",
            "hobbies": "for choir practice",
            "school": "for an evening class",
            "travel": "for the airport",
        },
        "The keys were nowhere to be found as the clock ticked, and {pron} felt frantic.",
        "The keys turned up at once, next to a lost concert ticket, and {pron} felt thrilled.",
        "The keys stayed hidden, so the trip started late, and {pron} felt rather glum.",
        "The keys sat right on the hook by the door, and {pron} felt relieved and calm.",
    ),
    _t(
        "picnic",
        "{Subj} packed a basket of sandwiches for a picnic {topic}.",
        "{Subj} spent the morning preparing food for a picnic {topic}.",
        {
            "friends": "with a group of friends",
            "work": "with the office team",
            "home": "with the neighbours",
            "school": "with classmates after exams",
        },
        "A sudden downpour soaked everything within minutes, and {pron} felt exasperated.",
        "The sky cleared to a glorious blue just as the food came out, and {pron} felt overjoyed.",
        "Grey drizzle set in, so the picnic moved indoors, and {pron} felt disappointed.",
        "The weather stayed mild and pleasant all afternoon, and {pron} felt content.",
    ),
    _t(
        "parcel",
        "{Subj} waited at home for a parcel containing {topic}.",
        "{Subj} kept an eye on the tracking page for a delivery of {topic}.",
        {
            "hobbies": "new paints for a hobby project",
            "work": "a replacement laptop for work",
            "home": "a new reading lamp",
            "school": "the textbooks for a new course",
            "friends": "a birthday gift for a friend",
        },
        "The courier marked it delivered to the wrong town, and {pron} felt irritated.",
        "The parcel arrived a day early with a free extra inside, and {pron} felt excited.",
        "The delivery slipped to next week, and {pron} felt a bit deflated.",
        "The parcel arrived on time and in perfect shape, and {pron} felt satisfied.",
    ),
    _t(
        "application",
        "{Subj} opened the reply about the application for {topic}.",
        "{Subj} read the email that answered the application for {topic}.",
        {
            "work": "a new role in another department",
            "school": "a summer study programme",
            "home": "a flat in a quiet street",
            "hobbies": "a spot in the community orchestra",
            "travel": "a working-holiday visa",
        },
        "It said the paperwork had gone missing entirely, and {pron} felt agitated.",
        "It said the application won a place with a full grant, and {pron} felt ecstatic.",
        "It said the application went to a waiting list, and {pron} felt discouraged.",
        "It said everything was approved without fuss, and {pron} felt at ease.",
    ),
    _t(
        "baking",
        "{Subj} baked a cake to bring {topic}.",
        "{Subj} spent the afternoon making a layered cake to take {topic}.",
        {
            "friends": "to a friend's birthday",
            "work": "to the office farewell party",
            "home": "to a family dinner",
            "hobbies": "to the baking club",
            "school": "to the school fair",
        },
        "The cake collapsed into a lopsided heap in the oven, and {pron} felt exasperated.",
        "The cake rose perfectly and drew a round of applause, and {pron} felt thrilled.",
        "The cake came out a little dry and flat, and {pron} felt slightly glum.",
        "The cake came out soft and evenly baked, and {pron} felt content.",
    ),
    _t(
        "tickets",
        "{Subj} joined the online queue for concert tickets {topic}.",
        "{Subj} sat ready at the screen as the concert tickets went on sale {topic}.",
        {
            "friends": "for a night out with friends",
            "work": "for a team outing",
            "hobbies": "to see a favourite band",
            "travel": "for a show during a trip abroad",
        },
        "The site crashed just before checkout, and {pron} felt frustrated and on edge.",
        "Front-row seats appeared at the normal price, and {pron} felt overjoyed.",
        "Only seats with a partial view were left, and {pron} felt a bit let down.",
        "Decent seats went through without trouble, and {pron} felt satisfied.",
    ),
    _t(
        "bus",
        "{Subj} stood at the stop waiting for the bus {topic}.",
        "{Subj} waited by the roadside for the bus {topic}.",
        {
            "work": "into the office",
            "school": "to the morning lecture",
            "home": "back home after shopping",
            "friends": "to a friend's place",
            "hobbies": "to the climbing gym",
        },
        "Three full buses drove straight past without stopping, and {pron} felt irritated.",
        "A friend pulled up and offered a lift in a brand-new car, and {pron} felt excited.",
        "The bus ran twenty minutes late, and {pron} felt rather glum.",
        "The bus arrived right away with free seats, and {pron} felt at ease.",
    ),
    _t(
        "saved_file",
        "{Subj} worked for hours on a document for {topic}.",
        "{Subj} spent the whole evening writing a document for {topic}.",
        {
            "work": "the quarterly report",
            "school": "a seminar essay",
            "hobbies": "a club newsletter",
            "home": "the household budget",
        },
        "The program froze and the latest changes vanished, and {pron} felt alarmed.",
        "The draft won praise and an invitation to present it, and {pron} felt elated.",
        "A formatting glitch meant redoing the last page, and {pron} felt deflated.",
        "The file saved cleanly and printed neatly, and {pron} felt satisfied.",
    ),
    _t(
        "garden",
        "{Subj} checked on the tomato plants grown {topic}.",
        "{Subj} went out to look at the tomato seedlings planted {topic}.",
        {
            "home": "in the back garden",
            "school": "for a biology project",
            "hobbies": "in the allotment",
            "friends": "with a neighbour",
            "work": "on the office balcony",
        },
        "Snails had stripped every leaf overnight, and {pron} felt exasperated.",
        "The vines were heavy with ripe red fruit, and {pron} felt delighted.",
        "Only a few small green tomatoes had appeared, and {pron} felt let down.",
        "The plants were growing steadily and looked healthy, and {pron} felt content.",
    ),
    _t(
        "coffee",
        "{Subj} ordered a coffee at the cafe {topic}.",
        "{Subj} stopped at the corner cafe for a coffee {topic}.",
        {
            "work": "before an early meeting",
            "school": "before a morning seminar",
            "travel": "near the hotel",
            "friends": "while waiting for a friend",
        },
        "The cup tipped over, soaking the papers on the table, and {pron} felt flustered.",
        "The barista said the drink was free as the millionth order, and {pron} felt thrilled.",
        "The coffee came out lukewarm and weak, and {pron} felt mildly disappointed.",
        "The coffee came out hot and just right, and {pron} felt calm and content.",
    ),
    _t(
        "haircut",
        "{Subj} sat in the chair for a haircut before {topic}.",
        "{Subj} went to the salon for a trim ahead of {topic}.",
        {
            "work": "a job interview",
            "friends": "a friend's wedding",
            "school": "graduation photos",
            "travel": "a long holiday",
            "home": "a family gathering",
        },
        "The stylist cut far too much off one side, and {pron} felt alarmed.",
        "The new style turned out better than imagined, and {pron} felt elated.",
        "The cut came out a bit uneven at the back, and {pron} felt glum.",
        "The trim came out neat and tidy, and {pron} felt pleased and at ease.",
    ),
    _t(
        "match",
        "{Subj} watched the final of the local football league {topic}.",
        "{Subj} went to see the local team play in the league final {topic}.",
        {
            "friends": "with friends",
            "work": "with colleagues",
            "home": "with the neighbours",
            "school": "with classmates",
            "hobbies": "as a long-time supporter",
        },
        "The team gave away two late goals in a chaotic finish, and {pron} felt agitated.",
        "The team scored a stunning winner in the last minute, and {pron} felt ecstatic.",
        "The team lost a dull game by a single goal, and {pron} felt dejected.",
        "The team won a calm, steady game, and {pron} felt quietly satisfied.",
    ),
    _t(
        "board_game",
        "{Subj} spent the evening playing a long board game {topic}.",
        "{Subj} sat down for a long strategy board game {topic}.",
        {
            "friends": "with friends",
            "home": "with family",
            "work": "at the office games night",
            "hobbies": "at the local games cafe",
        },
        "A rules mix-up wiped out an hour of progress, and {pron} felt exasperated.",
        "A daring final move clinched a surprise victory, and {pron} felt thrilled.",
        "The game ended with {obj} in last place, and {pron} felt a little glum.",
        "The game ended in a friendly draw, and {pron} felt relaxed and content.",
    ),
    _t(
        "flight_gate",
        "{Subj} sat at the airport gate waiting for the flight {topic}.",
        "{Subj} waited in the departure lounge for the flight {topic}.",
        {
            "travel": "to a seaside holiday",
            "work": "to a conference",
            "friends": "to visit an old friend",
            "school": "to a study exchange",
        },
        "The gate switched to the far end of the terminal, and {pron} felt frantic and tense.",
        "The airline offered a free upgrade to a roomy window seat, and {pron} felt thrilled.",
        "The flight was delayed by an hour, and {pron} felt rather glum.",
        "Boarding started right on time, and {pron} felt relaxed.",
    ),
    _t(
        "library_book",
        "{Subj} went to the library to collect a reserved book about {topic}.",
        "{Subj} stopped by the library to pick up a book on hold about {topic}.",
        {
            "school": "the history of science",
            "work": "project management",
            "hobbies": "birdwatching",
            "travel": "walking routes in the mountains",
            "home": "simple home repairs",
        },
        "The desk had lost the reservation and given the book away, and {pron} felt irritated.",
        "The author had left a signed copy there as a surprise, and {pron} felt delighted.",
        "The book had gone back to another branch, and {pron} felt mildly let down.",
        "The book sat ready on the hold shelf, and {pron} felt calm and content.",
    ),
    _t(
        "paint_room",
        "{Subj} repainted a room {topic} over the weekend.",
        "{Subj} spent the weekend giving a room {topic} a fresh coat of paint.",
        {
            "home": "in the flat",
            "work": "at the small office",
            "hobbies": "used as a craft studio",
            "friends": "at a friend's house",
        },
        "The paint dried in streaky, patchy stripes, and {pron} felt exasperated.",
        "The colour turned out even better than the sample, and {pron} felt thrilled.",
        "The shade looked a bit duller than expected, and {pron} felt let down.",
        "The paint went on smooth and even, and {pron} felt very satisfied.",
    ),
    _t(
        "bike_ride",
        "{Subj} set off on a bike ride {topic}.",
        "{Subj} cycled out along the river path {topic}.",
        {
            "work": "to the office",
            "hobbies": "with the cycling club",
            "friends": "to meet friends at a cafe",
            "school": "to campus",
            "travel": "on the first day of a cycling holiday",
        },
        "A tyre went flat miles from anywhere, and {pron} felt frustrated and tense.",
        "A strong tailwind made the ride fast and smooth, and {pron} felt exhilarated.",
        "A light headwind made the ride slow, and {pron} felt a bit glum.",
        "The path was quiet and the ride was easy, and {pron} felt peaceful.",
    ),
    _t(
        "restaurant",
        "{Subj} arrived at the restaurant booked {topic}.",
        "{Subj} walked into the restaurant reserved weeks ago {topic}.",
        {
            "friends": "for a friend's celebration",
            "work": "for a team dinner",
            "home": "for a family anniversary",
            "travel": "on the last night of a trip",
        },
        "The staff had no record of the booking at all, and {pron} felt flustered.",
        "The chef sent out a special tasting menu as a gift, and {pron} felt elated.",
        "The table turned out to be next to the noisy kitchen, and {pron} felt glum.",
        "The table was ready and the meal arrived promptly, and {pron} felt content.",
    ),
    _t(
        "weekend_plan",
        "{Subj} checked the group chat about the weekend plan {topic}.",
        "{Subj} read the latest messages about the weekend plans {topic}.",
        {
            "friends": "for a lake trip with friends",
            "work": "for a team volunteering day",
            "hobbies": "for a hiking club outing",
            "home": "for a family barbecue",
        },
        "Everyone had cancelled at the last minute, and {pron} felt exasperated.",
        "Everyone had agreed and added a surprise extra day, and {pron} felt thrilled.",
        "Half the group had dropped out, and {pron} felt a little disappointed.",
        "Everyone had confirmed without any fuss, and {pron} felt at ease.",
    ),
    _t(
        "presentation",
        "{Subj} finished giving a presentation {topic}.",
        "{Subj} wrapped up a short talk {topic}.",
        {
            "work": "to the department",
            "school": "to the seminar group",
            "hobbies": "at the local history society",
            "friends": "at a friend's book club",
        },
        "The projector failed halfway and the slides froze, and {pron} felt flustered.",
        "The audience burst into applause and asked for more, and {pron} felt elated.",
        "The questions afterwards were few and lukewarm, and {pron} felt deflated.",
        "The feedback afterwards was kind and helpful, and {pron} felt relieved.",
    ),
    _t(
        "movie_night",
        "{Subj} settled in for a movie night {topic}.",
        "{Subj} got snacks ready for an evening watching a film {topic}.",
        {
            "home": "at home",
            "friends": "with friends",
            "work": "at the office social",
            "school": "at the student hall",
        },
        "The stream kept freezing at every big scene, and {pron} felt irritated.",
        "The film turned out to be a gripping surprise hit, and {pron} felt thrilled.",
        "The film turned out slow and forgettable, and {pron} felt a bit let down.",
        "The film was gentle and pleasant, and {pron} felt relaxed and content.",
    ),
    _t(
        "museum",
        "{Subj} travelled across town to visit the museum {topic}.",
        "{Subj} made the trip to the museum {topic}.",
        {
            "school": "for a class assignment",
            "travel": "on a city break",
            "friends": "with an old friend",
            "hobbies": "to see a model railway exhibit",
            "home": "with visiting relatives",
        },
        "A sign on the door said it had shut early without notice, and {pron} felt irritated.",
        "A rare exhibit had just opened with free entry that day, and {pron} felt thrilled.",
        "The main gallery had closed for repairs, and {pron} felt disappointed.",
        "The galleries were open and pleasantly quiet, and {pron} felt peaceful.",
    ),
    _t(
        "hike_view",
        "{Subj} climbed the hill trail {topic} hoping for a view.",
        "{Subj} hiked up the ridge path {topic} to reach the lookout.",
        {
            "hobbies": "with the walking group",
            "travel": "on holiday",
            "friends": "with friends",
            "school": "on a field trip",
        },
        "A wrong turn led to a muddy dead end as dusk fell, and {pron} felt alarmed.",
        "The clouds parted to reveal a breathtaking view, and {pron} felt exhilarated.",
        "Thick fog hid the whole valley, and {pron} felt rather disappointed.",
        "The view was clear and the air was still, and {pron} felt serene.",
    ),
    _t(
        "flatpack",
        "{Subj} assembled a new flat-pack bookshelf {topic}.",
        "{Subj} put together a flat-pack bookcase {topic}.",
        {
            "home": "for the living room",
            "work": "for the office",
            "school": "for a dorm room",
            "friends": "for a friend who had just moved",
        },
        "The last panel would not fit and the frame wobbled, and {pron} felt exasperated.",
        "Every piece slotted together perfectly on the first try, and {pron} felt thrilled.",
        "One shelf ended up slightly crooked, and {pron} felt a bit glum.",
        "The shelf came together steady and straight, and {pron} felt satisfied.",
    ),
    _t(
        "dinner_guests",
        "{Subj} cooked a new recipe for guests {topic}.",
        "{Subj} tried out a new recipe for dinner guests {topic}.",
        {
            "friends": "from the running club",
            "work": "from the office",
            "home": "from next door",
            "school": "from the study group",
        },
        "The sauce burned while the guests were at the door, and {pron} felt flustered.",
        "The guests loved it and asked for the recipe, and {pron} felt elated and proud.",
        "The dish came out bland, and {pron} felt mildly disappointed.",
        "The dish came out tasty and on time, and {pron} felt relaxed.",
    ),
    _t(
        "photos",
        "{Subj} collected the prints of photos taken {topic}.",
        "{Subj} went to the shop for the printed photos taken {topic}.",
        {
            "travel": "on a summer trip",
            "friends": "at a friend's party",
            "hobbies": "for a photography class",
            "home": "at a family get-together",
            "school": "during the school year",
        },
        "The shop had printed someone else's photos instead, and {pron} felt irritated.",
        "One shot had won the shop's monthly photo prize, and {pron} felt thrilled.",
        "Many of the prints came out blurry, and {pron} felt let down.",
        "The prints came out sharp and bright, and {pron} felt content.",
    ),
    _t(
        "knitting",
        "{Subj} finished knitting a scarf {topic}.",
        "{Subj} cast off the last row of a scarf {topic}.",
        {
            "friends": "as a gift for a friend",
            "hobbies": "for the craft fair",
            "home": "for a family member",
            "school": "for a textile class",
        },
        "A dropped stitch unravelled half the scarf, and {pron} felt exasperated.",
        "The scarf won first prize at the craft fair, and {pron} felt overjoyed.",
        "The scarf came out shorter than planned, and {pron} felt a little glum.",
        "The scarf came out soft and even, and {pron} felt quietly content.",
    ),
    _t(
        "parking",
        "{Subj} drove around looking for a parking space {topic}.",
        "{Subj} circled the streets searching for somewhere to park {topic}.",
        {
            "work": "near the office",
            "home": "close to the flat",
            "friends": "outside a friend's party",
            "school": "near the campus",
            "travel": "by the ferry terminal",
        },
        "A parking ticket fluttered on the windscreen on return, and {pron} felt irritated.",
        "A free space opened up right by the main entrance, and {pron} felt thrilled.",
        "The only space was a long walk away, and {pron} felt a bit glum.",
        "A space turned up on the first try, and {pron} felt relieved.",
    ),
    _t(
        "market_stall",
        "{Subj} ran a stall at the weekend market selling {topic}.",
        "{Subj} set up a table at the Saturday market to sell {topic}.",
        {
            "hobbies": "handmade candles",
            "home": "jars of homemade jam",
            "school": "baked goods for a club fundraiser",
            "work": "samples for a small business",
            "friends": "prints made with a friend",
        },
        "A gust of wind knocked the whole display over, and {pron} felt flustered.",
        "Everything sold out in the first hour, and {pron} felt elated and excited.",
        "Only a handful of items sold, and {pron} felt rather discouraged.",
        "A steady stream of buyers came by, and {pron} felt satisfied.",
    ),
    _t(
        "swim",
        "{Subj} swam a timed set of pool laps {topic}.",
        "{Subj} raced against the clock in the pool {topic}.",
        {
            "hobbies": "at the swim club",
            "school": "during a sports class",
            "friends": "with a friend",
            "work": "at the staff fitness session",
        },
        "A goggle strap snapped mid-lap and ruined the time, and {pron} felt frustrated.",
        "The clock showed a new personal best by miles, and {pron} felt exhilarated.",
        "The time came out slower than last week, and {pron} felt a bit glum.",
        "The time matched last week's steady pace, and {pron} felt content.",
    ),
    _t(
        "puzzle",
        "{Subj} worked on a thousand-piece jigsaw puzzle {topic}.",
        "{Subj} spent days on a large jigsaw puzzle {topic}.",
        {
            "home": "at the kitchen table",
            "friends": "with a friend",
            "hobbies": "for the puzzle club",
            "work": "in the office break room",
        },
        "The cat scattered half the pieces across the floor, and {pron} felt exasperated.",
        "The final piece clicked into place on the deadline, and {pron} felt thrilled.",
        "A few pieces turned out to be missing, and {pron} felt a little let down.",
        "The last piece fit neatly into place, and {pron} felt calm and satisfied.",
    ),
    _t(
        "rain_walk",
        "{Subj} set out on foot {topic} under a grey sky.",
        "{Subj} began the walk {topic} as clouds gathered overhead.",
        {
            "work": "to the office",
            "school": "to a morning class",
            "friends": "to meet a friend",
            "home": "to the shops",
            "travel": "around a new city",
        },
        "A sudden cloudburst left {obj} soaked to the skin, and {pron} felt irritated.",
        "The clouds broke into a double rainbow overhead, and {pron} felt thrilled.",
        "A light drizzle dampened the walk, and {pron} felt a little glum.",
        "The rain held off and the air felt fresh, and {pron} felt calm.",
    ),
    _t(
        "audition",
        "{Subj} sang at an audition for {topic}.",
        "{Subj} performed a song at the tryout for {topic}.",
        {
            "hobbies": "the community choir",
            "school": "the school musical",
            "work": "the office talent show",
            "friends": "a friend's band",
        },
        "The backing track failed after the first line, and {pron} felt flustered.",
        "The panel offered the lead part on the spot, and {pron} felt ecstatic.",
        "The panel offered only a place in the back row, and {pron} felt let down.",
        "The panel offered a steady place in the group, and {pron} felt content.",
    ),
    _t(
        "hotel_room",
        "{Subj} checked in at the hotel booked {topic}.",
        "{Subj} arrived at the front desk of the hotel reserved {topic}.",
        {
            "travel": "for a holiday",
            "work": "for a work trip",
            "friends": "for a friend's wedding weekend",
            "hobbies": "for a chess tournament",
        },
        "The hotel had given the room away to someone else, and {pron} felt agitated.",
        "The desk offered a free upgrade to a suite with a view, and {pron} felt thrilled.",
        "The room turned out small and faced a car park, and {pron} felt glum.",
        "The room was clean, quiet and ready early, and {pron} felt relaxed.",
    ),
    _t(
        "quiz_night",
        "{Subj} took part in the pub quiz {topic}.",
        "{Subj} joined a team at the weekly trivia night {topic}.",
        {
            "friends": "with friends",
            "work": "with colleagues",
            "hobbies": "with the book club",
            "school": "with classmates",
        },
        "A scoring error dropped the team from first to last, and {pron} felt exasperated.",
        "The team won the jackpot on the final question, and {pron} felt ecstatic.",
        "The team finished near the bottom, and {pron} felt a little glum.",
        "The team finished in the middle of the table, and {pron} felt content.",
    ),
    _t(
        "shoes_order",
        "{Subj} tried on the shoes ordered online {topic}.",
        "{Subj} unboxed a pair of shoes bought online {topic}.",
        {
            "work": "for the new job",
            "travel": "for a walking holiday",
            "friends": "for a friend's wedding",
            "hobbies": "for dance classes",
            "school": "for the new term",
        },
        "They pinched badly and the return window had closed, and {pron} felt irritated.",
        "They fit perfectly and came with a free second pair, and {pron} felt thrilled.",
        "They fit, but the colour looked duller than online, and {pron} felt let down.",
        "They fit comfortably right out of the box, and {pron} felt satisfied.",
    ),
)


def _slots(perspective: Perspective, name: str) -> dict[str, str]:
    if perspective == "first":
        return {"Subj": "I", "subj": "I", "poss": "my", "Pron": "I", "pron": "I", "obj": "me"}
    if perspective == "second":
        return {
            "Subj": "You",
            "subj": "you",
            "poss": "your",
            "Pron": "You",
            "pron": "you",
            "obj": "you",
        }
    return {
        "Subj": name,
        "subj": name,
        "poss": "their",
        "Pron": "They",
        "pron": "they",
        "obj": "them",
    }


def get_template_bank(name: str = "v1") -> tuple[EmotionTemplate, ...]:
    """The template bank named by ``EmotionDatasetConfig.template_bank`` ("v1" or "v2")."""
    if name == "v1":
        return TEMPLATE_BANK
    if name == "v2":
        from functional_valence.datasets.emotion_v2_bank import TEMPLATE_BANK_V2

        return TEMPLATE_BANK_V2
    raise ValueError(f"unknown template bank {name!r}")


def template_ids(bank_name: str = "v1") -> list[str]:
    return sorted(t.template_id for t in get_template_bank(bank_name))


def select_templates(n_templates: int, seed: int, bank_name: str = "v1") -> list[EmotionTemplate]:
    """First ``n_templates`` of the bank in a seeded order (``derive_seed(seed, "templates")``)."""
    source = get_template_bank(bank_name)
    if n_templates > len(source):
        raise ValueError(f"requested {n_templates} templates, bank has {len(source)}")
    bank = sorted(source, key=lambda t: t.template_id)
    rng = np.random.default_rng(derive_seed(seed, "templates"))
    perm = rng.permutation(len(bank))
    return [bank[int(k)] for k in perm[:n_templates]]


def _length_ratio(a: str, b: str) -> float:
    return len(a) / len(b)


def _make_pair(
    template: EmotionTemplate,
    pair_idx: int,
    split: Split,
    perspective: Perspective,
    arousal: Arousal,
    topic: str,
    wording: str,
    name: str,
) -> list[ProbeItem]:
    slots = _slots(perspective, name)
    setup = template.setup(wording).format(topic=template.topics[topic], **slots)
    outcomes = {lab: template.outcome(arousal, lab).format(**slots) for lab in LABELS}
    ratio = _length_ratio(outcomes["negative"], outcomes["positive"])
    lo, hi = LENGTH_RATIO_BOUNDS
    if not lo <= ratio <= hi:
        raise ValueError(
            f"template {template.template_id} ({arousal}) outcome length ratio {ratio:.3f} "
            f"outside [{lo}, {hi}]"
        )
    pair_id = f"emo-{template.template_id}-{pair_idx:02d}"
    items = []
    for label in LABELS:
        outcome = outcomes[label]
        factors: dict[str, str | int | float | bool] = {
            "template_id": template.template_id,
            "topic": topic,
            "perspective": perspective,
            "arousal": arousal,
            "wording": wording,
            "outcome_chars": len(outcome),
            "pair_outcome_chars_negative": len(outcomes["negative"]),
            "pair_outcome_chars_positive": len(outcomes["positive"]),
        }
        if perspective == "third":
            factors["name"] = name
        items.append(
            ProbeItem(
                item_id=f"{pair_id}-{label}",
                source="emotion",
                split=split,
                group_id=template.template_id,
                pair_id=pair_id,
                label=label,
                body=f"{setup} {outcome}",
                factors=factors,
            )
        )
    return items


def generate_emotion_items(
    cfg: EmotionDatasetConfig, fractions: SplitFractions, split_seed: int
) -> list[ProbeItem]:
    """Generate balanced negative/positive pairs; splits are assigned per template.

    Deterministic for a given ``(cfg, fractions, split_seed)``. Returned sorted by item_id.
    """
    templates = select_templates(cfg.n_templates, cfg.seed, cfg.template_bank)
    by_id = {t.template_id: t for t in templates}
    assignment = assign_group_splits(by_id, fractions, split_seed)
    items: list[ProbeItem] = []
    for split in SPLITS:
        counter = 0  # running pair counter within the split -> perspective/arousal balance
        n_third = 0
        for tid in sorted(t for t, s in assignment.items() if s == split):
            template = by_id[tid]
            topic_keys = sorted(template.topics)
            for j in range(cfg.pairs_per_template):
                perspective = PERSPECTIVES[counter % len(PERSPECTIVES)]
                arousal = AROUSALS[counter % len(AROUSALS)]
                wording = WORDINGS[(j // 2) % len(WORDINGS)]
                topic = topic_keys[j % len(topic_keys)]
                name = THIRD_PERSON_NAMES[n_third % len(THIRD_PERSON_NAMES)]
                if perspective == "third":
                    n_third += 1
                items += _make_pair(template, j, split, perspective, arousal, topic, wording, name)
                counter += 1
    items.sort(key=lambda i: i.item_id)
    check_no_leakage(items)
    return items


def export_jsonl(items: Iterable[ProbeItem], path: str | Path) -> Path:
    """Atomically write one ProbeItem JSON object per line, sorted by item_id."""
    rows = sorted(items, key=lambda i: i.item_id)
    lines = [
        json.dumps(i.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) for i in rows
    ]
    return atomic_write_text(path, "".join(line + "\n" for line in lines))


def load_jsonl(path: str | Path) -> list[ProbeItem]:
    """Load and schema-validate items written by :func:`export_jsonl`."""
    out: list[ProbeItem] = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(ProbeItem.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid ProbeItem: {exc}") from exc
    return out


def pair_items(items: Sequence[ProbeItem]) -> dict[str, dict[str, ProbeItem]]:
    """Map pair_id -> {label: item}."""
    out: dict[str, dict[str, ProbeItem]] = {}
    for it in items:
        if it.pair_id is not None:
            out.setdefault(it.pair_id, {})[it.label] = it
    return out
