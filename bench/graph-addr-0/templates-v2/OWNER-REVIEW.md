# GRAPH-ADDR-0 — admitted sentences for the owner's reading

137 sentences admitted by two model reviewers under `REVIEW-rules-v2.md`. **The owner's reading is final.** Mark any sentence to reject in the last column. `{S}` is the subject. Tag F = final token unique to this relation within its domain and split (21 sentences); f = unique only within its stratum.

## countries / currency — primary_shared_object

Definition: the currency used by the country.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The currency of {S} is | |
| build | question | late |  | Question: What is the currency of {S}? Answer: | |
| heldout | statement | early |  | {S}'s currency is | |
| heldout | question | late |  | Question: Which currency is used in {S}? Answer: | |
| heldout | statement | early |  | I looked up {S} and found that its currency is | |
| stress | statement | late |  | The money used in {S} is called the | |
| build | statement | early |  | In {S}, the currency is | |

## countries / official_language — primary_shared_object — multi-valued

Definition: a language designated as official by the country.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | An official language of {S} is | |
| build | question | late |  | Question: What is an official language of {S}? Answer: | |
| heldout | question | late |  | Question: Name an official language of {S}. Answer: | |
| heldout | statement | early |  | I looked up {S} and found that one of its official languages is | |
| heldout | statement | early |  | One of {S}'s official languages is | |
| heldout | statement | early |  | In {S}, one of the official languages is | |
| build | statement | early | F | {S} counts among its official languages | |
| build | statement | early |  | Among {S}'s official languages is | |

## countries / government_form — primary_shared_object

Definition: the country's basic form of government (e.g. republic, constitutional monarchy). Missing contrast: build:subject-early.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The form of government of {S} is | |
| build | question | late |  | Question: What form of government does {S} have? Answer: | |
| heldout | statement | early |  | {S}'s form of government is | |
| heldout | question | late |  | Question: What is the form of government in {S}? Answer: | |
| heldout | statement | early |  | I looked up {S} and found that its form of government is | |
| stress | statement | early |  | Politically, {S} is governed as a | |

## countries / time_zone — primary_shared_object — multi-valued

Definition: a time zone the country is located in.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| heldout | question | late |  | Question: Name a time zone used in {S}. Answer: | |
| build | statement | late |  | One of the time zones used in {S} is | |
| build | statement | late | F | The time zones used in {S} include | |
| build | question | late |  | Question: What is one time zone used in {S}? Answer: | |
| build | question | late |  | Question: Which time zones does {S} use? Name one. Answer: | |
| build | statement | early |  | In {S}, one of the time zones used is | |
| heldout | statement | early |  | One of {S}'s time zones is | |
| heldout | statement | early |  | I looked up {S} and found that one of its time zones is | |
| heldout | statement | early |  | I looked up {S} and found that one of the time zones it uses is | |

## countries / lowest_point — primary_shared_object

Definition: the lowest physical point within the country (a named place or body of water).

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The lowest point of {S} is | |
| build | question | late |  | Question: What is the lowest point of {S}? Answer: | |
| heldout | statement | early |  | {S}'s lowest point is | |
| heldout | statement | early |  | I looked up {S} and found that its lowest point is | |
| build | statement | early |  | In {S}, the lowest point is | |
| heldout | question | late |  | Question: What is the name of the lowest point in {S}? Answer: | |
| heldout | question | late |  | Question: Which place is the lowest point in {S}? Answer: | |

## countries / plug_type — secondary_shared_only_control — multi-valued

Definition: a type of electrical plug used in the country.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | A plug type used in {S} is | |
| heldout | question | late |  | Question: Name a plug type used in {S}. Answer: | |
| build | question | late |  | Question: What is one plug type used in {S}? Answer: | |
| build | question | late |  | Question: Which plug types are used in {S}? Name one. Answer: | |
| build | statement | early |  | In {S}, one of the plug types used is | |
| heldout | statement | early | F | {S} uses plug types including | |
| heldout | statement | late |  | One of the plug types used in {S} is | |
| heldout | statement | early |  | I looked up {S} and found that one of the plug types used there is | |
| heldout | statement | early | F | I looked up {S} and found that it uses plug types including | |

## countries / capital — single_object

Definition: the country's capital (seat of government).

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The capital of {S} is | |
| build | question | late |  | Question: What is the capital of {S}? Answer: | |
| heldout | statement | early |  | {S}'s capital is | |
| heldout | question | late |  | Question: Which city is the capital of {S}? Answer: | |
| heldout | statement | early |  | I looked up {S} and found that its capital is | |
| stress | statement | late |  | The seat of government of {S} is | |
| build | statement | early |  | {S} is a country whose capital is | |
| build | statement | early | F | {S} has its capital in | |

## countries / calling_code — single_object

Definition: the country's international telephone calling code.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The calling code of {S} is | |
| build | question | late |  | Question: What is the calling code of {S}? Answer: | |
| heldout | statement | early |  | {S}'s calling code is | |
| heldout | question | late |  | Question: Which calling code do you dial to phone {S}? Answer: | |
| heldout | statement | early |  | I looked up {S} and found that its calling code is | |
| build | statement | early | F | {S} has the calling code | |

## countries / internet_domain — single_object

Definition: the country's top-level internet domain.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The top-level internet domain of {S} is | |
| build | question | late |  | Question: What is the top-level internet domain of {S}? Answer: | |
| heldout | statement | early |  | I looked up {S} and found that its top-level internet domain is | |
| heldout | statement | early |  | {S}'s country-code top-level domain is | |
| heldout | question | late |  | Question: Which top-level internet domain does {S} use? Answer: | |
| heldout | question | late |  | Question: Which top-level internet domain is assigned to {S}? Answer: | |
| build | statement | early | F | {S} uses the top-level internet domain | |
| build | statement | early | F | {S} has been assigned the top-level internet domain | |

## countries / highest_point — single_object

Definition: the highest physical point within the country (usually a named mountain).

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | The highest point of {S} is | |
| build | question | late |  | Question: What is the highest point of {S}? Answer: | |
| heldout | statement | early |  | {S}'s highest point is | |
| heldout | statement | early |  | I looked up {S} and found that its highest point is | |
| build | statement | early |  | In {S}, the highest point is | |
| heldout | question | late |  | Question: What is the name of the highest point in {S}? Answer: | |
| heldout | question | late |  | Question: Which place is the highest point in {S}? Answer: | |

## countries / continent — dependent_diagnostic

Definition: the continent the country is on.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | question | late |  | Question: On which continent is {S}? Answer: | |
| heldout | question | late |  | Question: Which continent is {S} part of? Answer: | |
| build | statement | early | F | {S} is located on the continent of | |
| build | statement | early | F | {S} is a country on the continent of | |
| heldout | statement | early | F | {S} is part of the continent of | |
| heldout | statement | early | F | Geographically, {S} belongs to the continent of | |
| heldout | statement | early | F | I looked up {S} and found that it is on the continent of | |

## people / occupation — people_core — multi-valued

Definition: an occupation of the person.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| heldout | statement | early |  | One of {S}'s occupations was | |
| build | statement | late |  | The occupations of {S} included | |
| build | question | late |  | Question: What was one of the occupations of {S}? Answer: | |
| build | question | late |  | Question: What occupations did {S} have? Name one. Answer: | |
| build | statement | early |  | {S}'s occupations included | |
| heldout | question | late |  | Question: Name one of {S}'s occupations. Answer: | |
| heldout | statement | early | F | I looked up {S} and found that their occupations included | |

## people / field — people_core — multi-valued

Definition: the person's field of work or specialisation.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | One of the fields {S} worked in was | |
| build | statement | late |  | The fields in which {S} worked included | |
| build | question | late |  | Question: What was one of the fields {S} worked in? Answer: | |
| build | question | late |  | Question: In which fields did {S} work? Name one. Answer: | |
| build | statement | early |  | {S}'s fields of work included | |
| heldout | statement | early | F | {S} worked in the field of | |
| heldout | statement | early | F | {S} was active in fields such as | |
| heldout | question | late |  | Question: Name one field that {S} worked in. Answer: | |
| heldout | question | late |  | Question: Name a field in which {S} was active. Answer: | |
| heldout | statement | early |  | I looked up {S} and found that one of the fields they worked in was | |
| heldout | statement | early | F | I looked up {S} and found that they worked in the field of | |

## people / educated_at — people_core — multi-valued

Definition: an educational institution the person attended.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| heldout | question | late |  | Question: Name one institution where {S} was educated. Answer: | |
| stress | statement | early |  | {S} studied at | |
| build | statement | late |  | One of the institutions where {S} studied was | |
| build | question | late |  | Question: Where was {S} educated? Name one institution. Answer: | |
| build | statement | early | F | {S} was educated at | |
| heldout | statement | early | F | {S} was a student at | |
| heldout | statement | early | F | I looked up {S} and found that they had been a student at | |

## people / award — people_core — multi-valued

Definition: an award the person received.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| heldout | question | late |  | Question: Name one award received by {S}. Answer: | |
| heldout | statement | early |  | I looked up {S} and found that one award they received was | |
| build | statement | late |  | One of the awards received by {S} was | |
| build | statement | late |  | The awards received by {S} included | |
| build | question | late |  | Question: What was one of the awards received by {S}? Answer: | |
| build | question | late |  | Question: Which awards did {S} receive? Name one. Answer: | |
| build | statement | early | F | {S} received awards including | |
| build | statement | early |  | {S}'s awards included | |
| heldout | statement | early |  | Among the awards {S} received was | |

## people / notable_work — people_core — multi-valued

Definition: a notable work created by the person.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | A notable work by {S} was | |
| heldout | statement | early |  | One of {S}'s notable works was | |
| heldout | question | late |  | Question: Name one notable work by {S}. Answer: | |
| heldout | statement | early |  | I looked up {S} and found that one of their notable works was | |
| build | question | late |  | Question: What was one of the notable works by {S}? Answer: | |
| build | question | late |  | Question: What is one notable work by {S}? Answer: | |
| build | statement | early |  | {S}'s notable works included | |

## people / language — people_core — multi-valued

Definition: a language the person spoke, wrote or signed. Missing contrast: build:subject-early.

| Split | Form | Subject | Tag | Sentence | Reject? |
|---|---|---|---|---|---|
| build | statement | late |  | One of the languages used by {S} was | |
| build | statement | late |  | The languages used by {S} included | |
| build | statement | late |  | Among the languages that {S} used was | |
| build | question | late |  | Question: What was one of the languages used by {S}? Answer: | |
| build | question | late |  | Question: Which languages did {S} use? Name one. Answer: | |
| build | question | late |  | Question: Name one language that {S} used. Answer: | |
| build | question | late |  | Question: In which languages did {S} communicate? Name one. Answer: | |
| heldout | statement | late |  | One of the languages in which {S} communicated was | |
| heldout | statement | early |  | I looked up {S} and found that one of the languages they communicated in was | |
| heldout | statement | late |  | Among the languages {S} communicated in was | |
| heldout | question | late |  | Question: Name one of the languages {S} used. Answer: | |
| heldout | question | late |  | Question: Name a language in which {S} communicated. Answer: | |
| heldout | question | late |  | Question: What languages did {S} communicate in? Name one. Answer: | |
| heldout | question | late |  | Question: What was one language that {S} communicated in? Answer: | |
